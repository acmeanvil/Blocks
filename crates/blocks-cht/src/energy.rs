//! Monolithic Conservative Finite-Volume Solid+Fluid Energy Operator & Exact-Galerkin
//! 4-Level Brick-Sparse GMG-Preconditioned `BiCGSTAB` Solver (`f64`).
//!
//! Every interior face `(i, j)` stores a directed off-diagonal coupling `w_ij >= 0` combining:
//! - Harmonic / sub-voxel series thermal conductance `G_ij` across solid-solid, fluid-fluid,
//!   and solid-fluid (`phi = 0`) interfaces (exact flux & temperature continuity!)
//! - Unconditionally monotone first-order upwind advective heat transport `max(0, -F_ij)` in fluid.
//!
//! Exact Galerkin coarsening (`R A P` with piecewise-constant `P` and summed `R = P^T`) preserves
//! the M-matrix property at every coarse level (`2h, 4h, 8h`), yielding rapid convergence even
//! when `k_s / k_f > 10^4` (copper/aluminum heatsink in air)!

use std::sync::atomic::AtomicBool;

use blocks_core::{BlocksError, Result, check_cancelled, ensure_finite_f64, is_converged};
use blocks_fluid::{DomainFace, FluidResult};
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, EMPTY_BRICK, unpack_region_id};
use rayon::prelude::*;

use crate::model::{ChtProblem, ChtThermalBc};

/// 6 cardinal neighbor directions: `-X, +X, -Y, +Y, -Z, +Z`.
const DIRS: [(i32, i32, i32); 6] = [
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
];
const OPP_DIR: [usize; 6] = [1, 0, 3, 2, 5, 4];

/// One finite-volume M-matrix level on `n_bricks` bricks of size `dim^3` (`dim = 8, 4, 2, 1`).
///
/// Equation per cell `i`:
///   `diag[i] * T[i] - sum_{d=0..6} off[i][d] * T[nb(i, d)] = rhs[i]`
/// where every `off[i][d] >= 0` and `diag[i] >= sum_d off[i][d]`.
pub(crate) struct EnergyLevel {
    pub dim: usize,
    pub n_bricks: usize,
    /// Diagonal entry `A_ii` [W/K].
    pub diag: Vec<f64>,
    /// Positive neighbor weights `(-A_ij) >= 0` for the 6 cardinal neighbors `[-X, +X, -Y, +Y, -Z, +Z]`.
    pub off: Vec<[f64; 6]>,
    /// Precomputed neighbor cell index (or `u32::MAX` if domain boundary / missing brick).
    pub nb_idx: Vec<[u32; 6]>,
}

impl EnergyLevel {
    /// Build Level 0 (`dim = 8`) directly on `BrickGrid` using the solved LBM velocity field.
    pub fn build_fine(
        grid: &BrickGrid,
        fluid_res: &FluidResult,
        problem: &ChtProblem,
    ) -> Result<(Self, Vec<f64>, EnergyDiagnostics)> {
        let n_bricks = grid.num_bricks();
        let n = grid.total_voxel_slots();
        if n_bricks == 0 {
            return Err(BlocksError::EmptyDomain);
        }

        let h = grid.voxel_size as f64;
        let h2 = h * h;
        let h3 = h2 * h;
        let k_s = problem.solid_k_w_mk;
        let k_f = problem.fluid_k_w_mk;
        let rho_cp = problem.fluid_rho_cp_j_m3k;

        let [nbx, nby, nbz] = [
            grid.brick_dims[0] as usize,
            grid.brick_dims[1] as usize,
            grid.brick_dims[2] as usize,
        ];
        let gnx = nbx * BRICK_DIM;
        let gny = nby * BRICK_DIM;
        let gnz = nbz * BRICK_DIM;

        // Determine active global coordinate bounds of occupied bricks so DomainFace BCs attach
        // cleanly to the outermost fluid/solid layer on each side of the domain.
        let (mut gx_min, mut gy_min, mut gz_min) = (usize::MAX, usize::MAX, usize::MAX);
        let (mut gx_max, mut gy_max, mut gz_max) = (0usize, 0usize, 0usize);
        for &[bx, by, bz] in &grid.brick_coords {
            gx_min = gx_min.min(bx as usize * BRICK_DIM);
            gy_min = gy_min.min(by as usize * BRICK_DIM);
            gz_min = gz_min.min(bz as usize * BRICK_DIM);
            gx_max = gx_max.max((bx as usize + 1) * BRICK_DIM - 1);
            gy_max = gy_max.max((by as usize + 1) * BRICK_DIM - 1);
            gz_max = gz_max.max((bz as usize + 1) * BRICK_DIM - 1);
        }
        let _ = (gnx, gny, gnz);

        let is_on_face = |gx: usize, gy: usize, gz: usize, face: DomainFace| -> bool {
            match face {
                DomainFace::XMin => gx == gx_min,
                DomainFace::XMax => gx == gx_max,
                DomainFace::YMin => gy == gy_min,
                DomainFace::YMax => gy == gy_max,
                DomainFace::ZMin => gz == gz_min,
                DomainFace::ZMax => gz == gz_max,
            }
        };

        // Pre-count solid cells on any `SolidFacePower` face to distribute exact total power [W].
        let mut face_solid_counts = [0usize; 6];
        let is_solid = |idx: usize| -> bool { !fluid_res.is_fluid[idx] };

        for (b, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
            let base = b * BRICK_VOL;
            for lz in 0..BRICK_DIM {
                let gz = bz as usize * BRICK_DIM + lz;
                for ly in 0..BRICK_DIM {
                    let gy = by as usize * BRICK_DIM + ly;
                    for lx in 0..BRICK_DIM {
                        let gx = bx as usize * BRICK_DIM + lx;
                        let idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                        if !is_solid(idx) {
                            continue;
                        }
                        if gx == gx_min {
                            face_solid_counts[0] += 1;
                        }
                        if gx == gx_max {
                            face_solid_counts[1] += 1;
                        }
                        if gy == gy_min {
                            face_solid_counts[2] += 1;
                        }
                        if gy == gy_max {
                            face_solid_counts[3] += 1;
                        }
                        if gz == gz_min {
                            face_solid_counts[4] += 1;
                        }
                        if gz == gz_max {
                            face_solid_counts[5] += 1;
                        }
                    }
                }
            }
        }

        // Precompute neighbor indices & face couplings across all bricks in parallel.
        let mut diag = vec![0.0f64; n];
        let mut off = vec![[0.0f64; 6]; n];
        let mut nb_idx = vec![[u32::MAX; 6]; n];
        let mut rhs = vec![0.0f64; n];

        let mut inlet_face: Option<(DomainFace, f64)> = None;
        let mut outlet_face: Option<DomainFace> = None;
        for bc in &problem.thermal_bcs {
            match *bc {
                ChtThermalBc::InletTemperature { face, temp_k } => {
                    inlet_face = Some((face, temp_k))
                }
                ChtThermalBc::Outlet { face } => outlet_face = Some(face),
                _ => {}
            }
        }
        // Solve in excess temperature theta = T - t_ref so inlet theta = 0 and tiny LBM velocity
        // divergence can never create a fake Kelvin-baseline heat sink (Patankar 1980).
        let t_ref = inlet_face.map(|(_, t)| t).unwrap_or(problem.t_ref_k);

        // Assemble interior diffusive + continuity-consistent upwind advective fluxes & BCs.
        let mut total_heat_in_w = 0.0f64;
        for (b, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
            let base = b * BRICK_VOL;
            for lz in 0..BRICK_DIM {
                let gz = bz as usize * BRICK_DIM + lz;
                for ly in 0..BRICK_DIM {
                    let gy = by as usize * BRICK_DIM + ly;
                    for lx in 0..BRICK_DIM {
                        let gx = bx as usize * BRICK_DIM + lx;
                        let idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                        let solid_i = is_solid(idx);
                        let ki = if solid_i { k_s } else { k_f };
                        let ui = fluid_res.velocity_m_s[idx];

                        let mut d_sum = 0.0f64;
                        let mut cell_off = [0.0f64; 6];
                        let mut cell_nb = [u32::MAX; 6];

                        for (dir, &(dx, dy, dz)) in DIRS.iter().enumerate() {
                            if let Some(j) = neighbor_cell(
                                grid,
                                BRICK_DIM,
                                b,
                                lx as i32 + dx,
                                ly as i32 + dy,
                                lz as i32 + dz,
                            ) {
                                cell_nb[dir] = j as u32;
                                let solid_j = is_solid(j);
                                let kj = if solid_j { k_s } else { k_f };

                                // Exact sub-voxel series thermal conductance across solid-fluid interfaces,
                                // harmonic mean elsewhere!
                                let g_ij = if solid_i != solid_j {
                                    let phi_s =
                                        if solid_i { grid.phi[idx] } else { grid.phi[j] } as f64;
                                    let ds = (-phi_s).clamp(0.05 * h, 0.95 * h);
                                    let df = (h - ds).max(0.05 * h);
                                    h2 / (ds / k_s + df / k_f)
                                } else {
                                    (2.0 * ki * kj / (ki + kj)) * h
                                };

                                // Continuity-consistent upwind advection between fluid cells:
                                // rho*cp*(u . grad theta) = sum_j max(0, -F_ij) * (theta_i - theta_j).
                                // Guarantees exact constant preservation (A*1 = 0) and M-matrix monotonicity!
                                let adv_in = if !solid_i && !solid_j {
                                    let uj = fluid_res.velocity_m_s[j];
                                    let u_face = 0.5
                                        * ((ui[0] + uj[0]) as f64 * dx as f64
                                            + (ui[1] + uj[1]) as f64 * dy as f64
                                            + (ui[2] + uj[2]) as f64 * dz as f64);
                                    let f_ij = rho_cp * h2 * u_face;
                                    (-f_ij).max(0.0)
                                } else {
                                    0.0
                                };

                                cell_off[dir] = g_ij + adv_in;
                                d_sum += g_ij + adv_in;
                            }
                        }

                        // Outer fluid inlet BC (in excess temperature theta = T - t_ref):
                        // Outlet needs no extra term because upwind inflow already gives zero gradient!
                        if !solid_i
                            && let Some((iface, t_in)) = inlet_face
                            && is_on_face(gx, gy, gz, iface)
                        {
                            let (nx, ny, nz) = face_inward_normal(iface);
                            let u_in = (ui[0] as f64 * nx + ui[1] as f64 * ny + ui[2] as f64 * nz)
                                .max(0.0);
                            let c_in = rho_cp * h2 * u_in + 2.0 * k_f * h;
                            d_sum += c_in;
                            rhs[idx] += c_in * (t_in - t_ref);
                        }

                        // Solid thermal BCs (heat flux, total power, Dirichlet temperature, volumetric heat)
                        let mut dirichlet_t: Option<f64> = None;
                        if solid_i {
                            let rid = unpack_region_id(grid.flags_region[idx]);
                            for bc in &problem.thermal_bcs {
                                match *bc {
                                    ChtThermalBc::SolidFaceHeatFlux { face, q_w_m2 } => {
                                        if is_on_face(gx, gy, gz, face) {
                                            let q = q_w_m2 * h2;
                                            rhs[idx] += q;
                                            total_heat_in_w += q;
                                        }
                                    }
                                    ChtThermalBc::SolidFacePower { face, power_w } => {
                                        if is_on_face(gx, gy, gz, face) {
                                            let cnt = face_solid_counts[face_index(face)].max(1);
                                            let q = power_w / cnt as f64;
                                            rhs[idx] += q;
                                            total_heat_in_w += q;
                                        }
                                    }
                                    ChtThermalBc::SolidFaceTemperature { face, temp_k } => {
                                        if is_on_face(gx, gy, gz, face) {
                                            dirichlet_t = Some(temp_k);
                                        }
                                    }
                                    ChtThermalBc::RegionHeatFlux { region_id, q_w_m2 } => {
                                        if rid == region_id {
                                            let area = (grid.surf_area[idx] as f64).max(h2);
                                            let q = q_w_m2 * area;
                                            rhs[idx] += q;
                                            total_heat_in_w += q;
                                        }
                                    }
                                    ChtThermalBc::RegionTemperature { region_id, temp_k } => {
                                        if rid == region_id {
                                            dirichlet_t = Some(temp_k);
                                        }
                                    }
                                    ChtThermalBc::SolidVolumetricHeat { q_w_m3 } => {
                                        let q = q_w_m3 * (grid.vol_frac[idx] as f64) * h3;
                                        rhs[idx] += q;
                                        total_heat_in_w += q;
                                    }
                                    ChtThermalBc::InletTemperature { .. }
                                    | ChtThermalBc::Outlet { .. } => {}
                                }
                            }
                        }

                        if let Some(t_pin) = dirichlet_t {
                            let pen = 1e6 * (k_s * h).max(1.0);
                            d_sum += pen;
                            rhs[idx] += pen * (t_pin - t_ref);
                        }

                        // Ensure non-zero diagonal for any isolated/dead cell
                        diag[idx] = d_sum.max(1e-18);
                        off[idx] = cell_off;
                        nb_idx[idx] = cell_nb;
                    }
                }
            }
        }

        let diag_info = EnergyDiagnostics {
            total_heat_in_w,
            inlet_face,
            outlet_face,
            bounds_gmin: [gx_min, gy_min, gz_min],
            bounds_gmax: [gx_max, gy_max, gz_max],
        };

        Ok((
            Self {
                dim: BRICK_DIM,
                n_bricks,
                diag,
                off,
                nb_idx,
            },
            rhs,
            diag_info,
        ))
    }

    /// Exact Galerkin restriction `A_coarse = R * A_fine * P` (`dim -> dim / 2`)
    /// where `P` is piecewise-constant prolongation and `R = P^T` is 2×2×2 cell summation.
    /// Strictly preserves the conservative M-matrix property at every coarse level!
    pub fn galerkin_coarsen(&self, grid: &BrickGrid) -> Self {
        let fine_dim = self.dim;
        let coarse_dim = fine_dim / 2;
        let fv = fine_dim * fine_dim * fine_dim;
        let cv = coarse_dim * coarse_dim * coarse_dim;
        let n_bricks = self.n_bricks;
        let n_coarse = n_bricks * cv;

        let mut diag = vec![0.0f64; n_coarse];
        let mut off = vec![[0.0f64; 6]; n_coarse];
        let mut nb_idx = vec![[u32::MAX; 6]; n_coarse];

        let fine_to_coarse = |fi: usize| -> usize {
            let b = fi / fv;
            let rem = fi % fv;
            let fx = rem % fine_dim;
            let fy = (rem / fine_dim) % fine_dim;
            let fz = rem / (fine_dim * fine_dim);
            let cx = fx / 2;
            let cy = fy / 2;
            let cz = fz / 2;
            b * cv + cx + coarse_dim * (cy + coarse_dim * cz)
        };

        // Precompute coarse neighbor map
        for b in 0..n_bricks {
            let base = b * cv;
            for cz in 0..coarse_dim {
                for cy in 0..coarse_dim {
                    for cx in 0..coarse_dim {
                        let ci = base + cx + coarse_dim * (cy + coarse_dim * cz);
                        for (d, &(dx, dy, dz)) in DIRS.iter().enumerate() {
                            if let Some(cj) = neighbor_cell(
                                grid,
                                coarse_dim,
                                b,
                                cx as i32 + dx,
                                cy as i32 + dy,
                                cz as i32 + dz,
                            ) {
                                nb_idx[ci][d] = cj as u32;
                            }
                        }
                    }
                }
            }
        }

        // Exact Galerkin sum: for each fine cell i in coarse cell I:
        // - If fine neighbor j is ALSO in I, internal flux cancels out of diag[I]: diag[I] -= off[i][d]
        // - If fine neighbor j is in coarse neighbor J (direction d), off[I][d] += off[i][d].
        for b in 0..n_bricks {
            let fbase = b * fv;
            for fz in 0..fine_dim {
                for fy in 0..fine_dim {
                    for fx in 0..fine_dim {
                        let fi = fbase + fx + fine_dim * (fy + fine_dim * fz);
                        let ci =
                            b * cv + (fx / 2) + coarse_dim * ((fy / 2) + coarse_dim * (fz / 2));
                        diag[ci] += self.diag[fi];
                        for d in 0..6 {
                            let j = self.nb_idx[fi][d];
                            let w = self.off[fi][d];
                            if j == u32::MAX || w == 0.0 {
                                continue;
                            }
                            let cj = fine_to_coarse(j as usize);
                            if cj == ci {
                                diag[ci] -= w;
                            } else {
                                off[ci][d] += w;
                            }
                        }
                    }
                }
            }
        }

        for d in &mut diag {
            if *d < 1e-18 {
                *d = 1e-18;
            }
        }

        Self {
            dim: coarse_dim,
            n_bricks,
            diag,
            off,
            nb_idx,
        }
    }

    /// Matrix-vector product `y = A * x` in parallel across bricks (`f64`).
    pub fn apply(&self, x: &[f64], y: &mut [f64]) {
        y.par_iter_mut().enumerate().for_each(|(i, yi)| {
            let mut sum = self.diag[i] * x[i];
            let o = self.off[i];
            let nb = self.nb_idx[i];
            for d in 0..6 {
                let j = nb[d];
                if j != u32::MAX {
                    sum -= o[d] * x[j as usize];
                }
            }
            *yi = sum;
        });
    }

    /// Parallel Red-Black Gauss-Seidel sweep (exact 2-color checkerboard on `dim^3` bricks,
    /// ideal for both high `k_s/k_f` diffusion AND strong advection!).
    pub fn smooth_red_black(&self, grid: &BrickGrid, x: &mut [f64], rhs: &[f64], omega: f64) {
        let dim = self.dim;
        let cv = dim * dim * dim;
        let x_ptr = x.as_mut_ptr() as usize;
        for color in 0..2usize {
            (0..self.n_bricks).into_par_iter().for_each(|b| {
                let [bx, by, bz] = grid.brick_coords[b];
                let base = b * cv;
                let gx0 = bx as usize * dim;
                let gy0 = by as usize * dim;
                let gz0 = bz as usize * dim;
                let ptr = x_ptr as *mut f64;
                for lz in 0..dim {
                    let gz = gz0 + lz;
                    for ly in 0..dim {
                        let gy = gy0 + ly;
                        for lx in 0..dim {
                            let gx = gx0 + lx;
                            if ((gx + gy + gz) & 1) != color {
                                continue;
                            }
                            let i = base + lx + dim * (ly + dim * lz);
                            let o = self.off[i];
                            let nb = self.nb_idx[i];
                            let mut s = rhs[i];
                            // SAFETY: Red-black checkerboard guarantees no neighbor j shares the
                            // same parity color as cell i, so concurrent writes are disjoint.
                            unsafe {
                                for d in 0..6 {
                                    let j = nb[d];
                                    if j != u32::MAX {
                                        s += o[d] * *ptr.add(j as usize);
                                    }
                                }
                                let new_v = s / self.diag[i];
                                let old_v = *ptr.add(i);
                                *ptr.add(i) = old_v + omega * (new_v - old_v);
                            }
                        }
                    }
                }
            });
        }
    }
}

pub(crate) struct EnergyDiagnostics {
    pub total_heat_in_w: f64,
    pub inlet_face: Option<(DomainFace, f64)>,
    pub outlet_face: Option<DomainFace>,
    pub bounds_gmin: [usize; 3],
    pub bounds_gmax: [usize; 3],
}

/// 4-level Exact-Galerkin GMG hierarchy + `BiCGSTAB` solver for monolithic CHT energy.
pub(crate) struct EnergyGmgHierarchy {
    pub levels: Vec<EnergyLevel>,
}

impl EnergyGmgHierarchy {
    pub fn build(fine: EnergyLevel, grid: &BrickGrid) -> Self {
        let l1 = fine.galerkin_coarsen(grid);
        let l2 = l1.galerkin_coarsen(grid);
        let l3 = l2.galerkin_coarsen(grid);
        Self {
            levels: vec![fine, l1, l2, l3],
        }
    }

    pub fn v_cycle(&self, grid: &BrickGrid, lv: usize, rhs: &[f64]) -> Vec<f64> {
        let level = &self.levels[lv];
        let mut x = vec![0.0f64; rhs.len()];
        if lv == self.levels.len() - 1 {
            for _ in 0..40 {
                level.smooth_red_black(grid, &mut x, rhs, 1.0);
            }
            return x;
        }
        level.smooth_red_black(grid, &mut x, rhs, 1.0);
        level.smooth_red_black(grid, &mut x, rhs, 1.0);

        let mut ax = vec![0.0f64; rhs.len()];
        level.apply(&x, &mut ax);
        let res: Vec<f64> = rhs
            .par_iter()
            .zip(ax.par_iter())
            .map(|(&r, &a)| r - a)
            .collect();
        let r_coarse = restrict_sum(&res, level.n_bricks, level.dim);
        let e_coarse = self.v_cycle(grid, lv + 1, &r_coarse);
        prolong_add(&e_coarse, &mut x, level.n_bricks, level.dim);

        level.smooth_red_black(grid, &mut x, rhs, 1.0);
        level.smooth_red_black(grid, &mut x, rhs, 1.0);
        x
    }

    /// Solve `A * T = rhs` using right-preconditioned `BiCGSTAB` with exact-Galerkin GMG V-cycles.
    ///
    /// Returns `(solution, iterations, relative_residual)`. A non-finite right-hand side,
    /// iterate or residual is `BlocksError::NonFiniteResult`; the cancel flag is polled once
    /// per iteration. A zero right-hand side is solved exactly (`x = t_init`, residual 0)
    /// instead of being reported as unconverged.
    pub fn solve_bicgstab(
        &self,
        grid: &BrickGrid,
        rhs: &[f64],
        t_init: f64,
        rel_tol: f64,
        max_iters: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<(Vec<f64>, usize, f64)> {
        let n = rhs.len();
        ensure_finite_f64("CHT energy right-hand side", rhs)?;
        let fine = &self.levels[0];
        let mut x = vec![t_init; n];

        let mut ax = vec![0.0f64; n];
        fine.apply(&x, &mut ax);
        let mut r: Vec<f64> = rhs
            .par_iter()
            .zip(ax.par_iter())
            .map(|(&b, &a)| b - a)
            .collect();

        let r0_abs = dot64(&r, &r).sqrt();
        if !r0_abs.is_finite() {
            return Err(BlocksError::NonFiniteResult(format!(
                "CHT energy initial residual is {r0_abs}"
            )));
        }
        if r0_abs == 0.0 {
            // The initial guess already satisfies the system (e.g. no heat input at all).
            return Ok((x, 0, 0.0));
        }
        let r0_norm = r0_abs;
        let r_hat = r.clone();
        let mut p = vec![0.0f64; n];
        let mut v = vec![0.0f64; n];
        let mut s = vec![0.0f64; n];
        let mut t = vec![0.0f64; n];

        let mut rho_old = 1.0f64;
        let mut alpha = 1.0f64;
        let mut omega = 1.0f64;
        let mut iters = 0usize;
        let mut rel_res = 1.0f64;

        for iter in 1..=max_iters {
            check_cancelled(cancel, "CHT energy BiCGSTAB iteration")?;
            blocks_core::progress::report(
                "cht_energy_bicgstab",
                iter - 1,
                Some(max_iters),
                Some(rel_res),
            );
            iters = iter;
            let rho = dot64(&r_hat, &r);
            if !rho.is_finite() {
                return Err(BlocksError::NonFiniteResult(format!(
                    "CHT energy BiCGSTAB broke down at iteration {iter}: rho = {rho}"
                )));
            }
            if rho.abs() < 1e-35 {
                break;
            }
            if iter == 1 {
                p.copy_from_slice(&r);
            } else {
                let beta = (rho / rho_old) * (alpha / omega);
                p.par_iter_mut()
                    .zip(r.par_iter())
                    .zip(v.par_iter())
                    .for_each(|((pi, &ri), &vi)| {
                        *pi = ri + beta * (*pi - omega * vi);
                    });
            }

            // Right preconditioning: y = M^-1 * p
            let y = self.v_cycle(grid, 0, &p);
            fine.apply(&y, &mut v);

            let rhat_v = dot64(&r_hat, &v);
            if !rhat_v.is_finite() {
                return Err(BlocksError::NonFiniteResult(format!(
                    "CHT energy BiCGSTAB broke down at iteration {iter}: r_hat'v = {rhat_v}"
                )));
            }
            if rhat_v.abs() < 1e-35 {
                break;
            }
            alpha = rho / rhat_v;

            s.par_iter_mut()
                .zip(r.par_iter())
                .zip(v.par_iter())
                .for_each(|((si, &ri), &vi)| {
                    *si = ri - alpha * vi;
                });

            let s_norm = dot64(&s, &s).sqrt();
            if is_converged(s_norm / r0_norm, rel_tol) {
                x.par_iter_mut()
                    .zip(y.par_iter())
                    .for_each(|(xi, &yi)| *xi += alpha * yi);
                rel_res = s_norm / r0_norm;
                break;
            }

            let z = self.v_cycle(grid, 0, &s);
            fine.apply(&z, &mut t);
            let tt = dot64(&t, &t);
            if !tt.is_finite() {
                return Err(BlocksError::NonFiniteResult(format!(
                    "CHT energy BiCGSTAB broke down at iteration {iter}: t't = {tt}"
                )));
            }
            if tt < 1e-35 {
                x.par_iter_mut()
                    .zip(y.par_iter())
                    .for_each(|(xi, &yi)| *xi += alpha * yi);
                rel_res = s_norm / r0_norm;
                break;
            }
            omega = dot64(&t, &s) / tt;

            x.par_iter_mut()
                .zip(y.par_iter())
                .zip(z.par_iter())
                .for_each(|((xi, &yi), &zi)| {
                    *xi += alpha * yi + omega * zi;
                });
            r.par_iter_mut()
                .zip(s.par_iter())
                .zip(t.par_iter())
                .for_each(|((ri, &si), &ti)| {
                    *ri = si - omega * ti;
                });

            rel_res = dot64(&r, &r).sqrt() / r0_norm;
            if !rel_res.is_finite() {
                return Err(BlocksError::NonFiniteResult(format!(
                    "CHT energy residual became {rel_res} at iteration {iter}"
                )));
            }
            rho_old = rho;
            if is_converged(rel_res, rel_tol) || omega.abs() < 1e-30 {
                break;
            }
        }
        ensure_finite_f64("CHT temperature solution", &x)?;

        Ok((x, iters, rel_res))
    }
}

fn dot64(a: &[f64], b: &[f64]) -> f64 {
    a.par_chunks(1024)
        .zip(b.par_chunks(1024))
        .map(|(ca, cb)| ca.iter().zip(cb.iter()).map(|(&x, &y)| x * y).sum::<f64>())
        .sum()
}

fn restrict_sum(fine: &[f64], n_bricks: usize, fine_dim: usize) -> Vec<f64> {
    let coarse_dim = fine_dim / 2;
    let fv = fine_dim * fine_dim * fine_dim;
    let cv = coarse_dim * coarse_dim * coarse_dim;
    let mut out = vec![0.0f64; n_bricks * cv];
    out.par_chunks_mut(cv).enumerate().for_each(|(b, dst)| {
        let src = &fine[b * fv..(b + 1) * fv];
        for cz in 0..coarse_dim {
            for cy in 0..coarse_dim {
                for cx in 0..coarse_dim {
                    let mut s = 0.0f64;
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

fn prolong_add(coarse: &[f64], fine: &mut [f64], _n_bricks: usize, fine_dim: usize) {
    let coarse_dim = fine_dim / 2;
    let fv = fine_dim * fine_dim * fine_dim;
    let cv = coarse_dim * coarse_dim * coarse_dim;
    fine.par_chunks_mut(fv).enumerate().for_each(|(b, dst)| {
        let src = &coarse[b * cv..(b + 1) * cv];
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
                                dst[fx + fine_dim * (fy + fine_dim * fz)] += val;
                            }
                        }
                    }
                }
            }
        }
    });
}

#[inline]
fn neighbor_cell(grid: &BrickGrid, dim: usize, b: usize, x: i32, y: i32, z: i32) -> Option<usize> {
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
        return None;
    }
    let cv = dim * dim * dim;
    Some(nb as usize * cv + nx + dim * (ny + dim * nz))
}

#[inline]
fn face_index(face: DomainFace) -> usize {
    match face {
        DomainFace::XMin => 0,
        DomainFace::XMax => 1,
        DomainFace::YMin => 2,
        DomainFace::YMax => 3,
        DomainFace::ZMin => 4,
        DomainFace::ZMax => 5,
    }
}

#[inline]
fn face_inward_normal(face: DomainFace) -> (f64, f64, f64) {
    let (x, y, z) = face_outward_normal(face);
    (-x, -y, -z)
}

#[inline]
pub(crate) fn face_outward_normal(face: DomainFace) -> (f64, f64, f64) {
    match face {
        DomainFace::XMin => (-1.0, 0.0, 0.0),
        DomainFace::XMax => (1.0, 0.0, 0.0),
        DomainFace::YMin => (0.0, -1.0, 0.0),
        DomainFace::YMax => (0.0, 1.0, 0.0),
        DomainFace::ZMin => (0.0, 0.0, -1.0),
        DomainFace::ZMax => (0.0, 0.0, 1.0),
    }
}

#[allow(dead_code)]
fn _opp_unused() -> [usize; 6] {
    OPP_DIR
}
