//! Matrix-free cell-centered Finite-Volume thermal conduction operator on `8³` bricks.
//!
//! Uses orientation-aware cut-cell face conductances and exact Scardovelli–Zaleski SDF
//! boundary areas `A_e` so convective cooling, fluxes, and curved Dirichlet walls avoid
//! staircasing bias while remaining strictly symmetric positive-definite (SPD) for PCG-GMG.

use blocks_core::unpack_oct_normal;
use blocks_grid::{
    BRICK_DIM, BRICK_VOL, BrickGrid, CELL_CUT_BOUNDARY, EMPTY_BRICK, unpack_cell_class,
    unpack_region_id,
};
use rayon::prelude::*;

use crate::model::{ThermalBc, ThermalProblem};

/// Minimum solid volume fraction for a voxel to participate in the thermal matrix.
pub const V_MIN: f32 = 0.05;

/// Precomputed per-voxel boundary & transient arrays for fast matrix-free sweeps.
pub struct ThermalSystemData {
    pub k_h: f32,
    /// Diagonal contribution from convection (`h * A_e`), cut-cell Dirichlet (`k * A_e / d_eff`),
    /// and implicit transient mass (`rho * c_p * v_e * h^3 / dt`).
    pub diag_bc: Vec<f32>,
    /// Right-hand side vector `b` [W].
    pub rhs: Vec<f32>,
    /// `diag_bc` and `rhs` before rounding to `f32` (N-22). A fixed-temperature row reads
    /// `g (T_bc - T)`; with `g` rounded in one place and `g T_bc` in another the boundary
    /// temperature is off by one `f32` step of `T_bc` (3e-5 K at 300 K), which is the whole
    /// signal when the temperature differences in the part are small. The `f64` outer loop
    /// uses this pair.
    pub diag_bc_f64: Vec<f64>,
    pub rhs_f64: Vec<f64>,
    /// Total system diagonal `A_ii` (internal conduction + `diag_bc`) for Jacobi / Chebyshev smoothing.
    pub diag_total: Vec<f32>,
    /// Active solid voxel mask (`1.0` if active else `0.0`), length = `num_bricks * 512`.
    pub active_vol: Vec<f32>,
    /// Per-voxel absolute normal components packed for fast orientation-aware face conductance.
    pub abs_normal: Vec<[f32; 3]>,
    /// Every piece of exact SDF boundary area and the active voxel that carries its boundary
    /// conditions. Area belonging to a sliver cut cell (`vol_frac < V_MIN`, which has no unknown
    /// of its own) is carried by its inward active neighbour instead of being dropped.
    pub boundary_patches: Vec<BoundaryPatch>,
    /// Boundary area [m²] of sliver cells that has no active neighbour at all and therefore
    /// could not be carried by any unknown (isolated specks). `0.0` for well-resolved geometry.
    pub orphaned_bc_area_m2: f64,
    /// Boundary area [m²] that was redistributed from sliver cells to their inward neighbour.
    pub redistributed_bc_area_m2: f64,
}

/// One piece of boundary surface attached to an active (unknown-carrying) voxel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryPatch {
    /// Active voxel slot whose equation receives this patch's boundary terms.
    pub voxel: usize,
    /// Exact cut-surface area [m²].
    pub area_m2: f64,
    /// Region tag of the surface (`0` = untagged).
    pub region_id: u16,
    /// Conduction distance [m] from the carrying voxel's solid centroid to the wall, used for
    /// the cut-cell Dirichlet conductance `k * A / d_eff`.
    pub d_eff_m: f64,
    /// `true` when the area was donated by a sliver cell rather than owned by `voxel`.
    pub redistributed: bool,
}

#[inline]
fn tile_index(tx: usize, ty: usize, tz: usize) -> usize {
    tx + 10 * (ty + 10 * tz)
}

#[inline]
fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
    lx + BRICK_DIM * (ly + BRICK_DIM * lz)
}

/// Symmetric orientation-aware cut-cell face conductance multiplier (dimensionless; multiply by `k * h`).
///
/// - Interior (`v_i = v_j = 1`): returns `1.0` (exact).
/// - Tangential boundary face (`v_i = v_j = v, theta = 0`): returns `v` (exact cross-section).
/// - Normal boundary face (`v_i = v, theta_i = 1, v_j = 1`): returns `1 / (0.5 + 0.5*v)` (exact
///   centroid-to-centroid distance to the solid slice centroid at `0.5 * v * h` from the wall!).
#[inline]
pub fn face_conductance_factor(vi: f32, ni_abs_axis: f32, vj: f32, nj_abs_axis: f32) -> f32 {
    let ti = if vi < 0.999 { ni_abs_axis } else { 0.0 };
    let tj = if vj < 0.999 { nj_abs_axis } else { 0.0 };

    let ap_i = if vi < 0.999 {
        1.0 - (1.0 - ti) * (1.0 - vi)
    } else {
        1.0
    };
    let ap_j = if vj < 0.999 {
        1.0 - (1.0 - tj) * (1.0 - vj)
    } else {
        1.0
    };

    let d_i = if vi < 0.999 {
        0.5 * (1.0 - ti + ti * vi)
    } else {
        0.5
    };
    let d_j = if vj < 0.999 {
        0.5 * (1.0 - tj + tj * vj)
    } else {
        0.5
    };

    let ap = ap_i.min(ap_j);
    let dist = (d_i + d_j).max(0.25);
    ap / dist
}

impl ThermalSystemData {
    /// Assemble per-voxel BC diagonals, RHS, and total diagonal in parallel across bricks.
    pub fn build(grid: &BrickGrid, problem: &ThermalProblem, prev_temp: Option<&[f32]>) -> Self {
        let total = grid.total_voxel_slots();
        let h = grid.voxel_size;
        let h3 = (h as f64).powi(3);
        let k = problem.conductivity_w_mk;
        let k_h = (k * h as f64) as f32;
        let dt_inv_mass = problem
            .transient_dt_s
            .map(|dt| problem.rho_cp_j_m3k * h3 / dt);

        let mut active_vol = vec![0.0f32; total];
        let mut abs_normal = vec![[0.0f32; 3]; total];
        let mut diag_bc = vec![0.0f32; total];
        let mut rhs = vec![0.0f32; total];

        // Pass 1 (parallel): activity mask, cut normals, transient mass and volumetric sources.
        let mut acc: Vec<(f64, f64)> = vec![(0.0, 0.0); total];
        active_vol
            .par_iter_mut()
            .zip(abs_normal.par_iter_mut())
            .zip(acc.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((av, an), dr))| {
                let v = grid.vol_frac[i];
                if v < V_MIN {
                    return;
                }
                *av = v;
                let fr = grid.flags_region[i];
                if unpack_cell_class(fr) == CELL_CUT_BOUNDARY {
                    let n = unpack_oct_normal(grid.surf_normal_oct[i]);
                    *an = [n[0].abs(), n[1].abs(), n[2].abs()];
                }
                let mut d_acc = 0.0f64;
                let mut r_acc = 0.0f64;
                if let Some(m_dt) = dt_inv_mass {
                    let m = m_dt * v as f64;
                    d_acc += m;
                    if let Some(t_prev) = prev_temp {
                        r_acc += m * t_prev[i] as f64;
                    }
                }
                for bc in &problem.bcs {
                    if let ThermalBc::HeatGeneration { q_w_m3 } = *bc {
                        r_acc += q_w_m3 * (v as f64) * h3;
                    }
                }
                *dr = (d_acc, r_acc);
            });

        // Pass 2: attach every piece of boundary area to an unknown-carrying voxel.
        let (boundary_patches, orphaned_bc_area_m2, redistributed_bc_area_m2) =
            collect_boundary_patches(grid, &active_vol);

        // Pass 3: surface boundary conditions, patch by patch.
        for patch in &boundary_patches {
            let (d_acc, r_acc) = &mut acc[patch.voxel];
            for bc in &problem.bcs {
                match *bc {
                    ThermalBc::HeatGeneration { .. } => {}
                    ThermalBc::Convection {
                        region_id,
                        h_w_m2k,
                        t_inf_k,
                    } => {
                        if region_matches(region_id, patch.region_id) {
                            let g = h_w_m2k * patch.area_m2;
                            *d_acc += g;
                            *r_acc += g * t_inf_k;
                        }
                    }
                    ThermalBc::HeatFlux { region_id, q_w_m2 } => {
                        if region_matches(region_id, patch.region_id) {
                            *r_acc += q_w_m2 * patch.area_m2;
                        }
                    }
                    ThermalBc::Temperature { region_id, temp_k } => {
                        if region_matches(region_id, patch.region_id) {
                            let g_dir = k * patch.area_m2 / patch.d_eff_m;
                            *d_acc += g_dir;
                            *r_acc += g_dir * temp_k;
                        }
                    }
                }
            }
        }
        let mut diag_bc_f64 = vec![0.0f64; total];
        let mut rhs_f64 = vec![0.0f64; total];
        for (i, &(d, r)) in acc.iter().enumerate() {
            diag_bc[i] = d as f32;
            rhs[i] = r as f32;
            diag_bc_f64[i] = d;
            rhs_f64[i] = r;
        }
        drop(acc);

        // Compute total diagonal A_ii in one brick pass (matches matrix-free operator exactly).
        let mut diag_total = vec![0.0f32; total];
        diag_total
            .par_chunks_mut(BRICK_VOL)
            .enumerate()
            .for_each(|(bid, dst)| {
                let adj = &grid.brick_adj[bid];
                let mut tv = [0.0f32; 1000];
                let mut tn = [[0.0f32; 3]; 1000];
                load_tile_geom(adj, &active_vol, &abs_normal, &mut tv, &mut tn);

                for lz in 0..BRICK_DIM {
                    let tz = lz + 1;
                    for ly in 0..BRICK_DIM {
                        let ty = ly + 1;
                        for lx in 0..BRICK_DIM {
                            let tx = lx + 1;
                            let li = local_index(lx, ly, lz);
                            let gi = bid * BRICK_VOL + li;
                            let ci = tile_index(tx, ty, tz);
                            let vc = tv[ci];
                            if vc <= 0.0 {
                                dst[li] = 0.0;
                                continue;
                            }
                            let nc = tn[ci];
                            let mut sum_g = 0.0f32;
                            let nbrs = [
                                (tile_index(tx - 1, ty, tz), 0usize),
                                (tile_index(tx + 1, ty, tz), 0usize),
                                (tile_index(tx, ty - 1, tz), 1usize),
                                (tile_index(tx, ty + 1, tz), 1usize),
                                (tile_index(tx, ty, tz - 1), 2usize),
                                (tile_index(tx, ty, tz + 1), 2usize),
                            ];
                            for (ni, axis) in nbrs {
                                let vn = tv[ni];
                                if vn > 0.0 {
                                    sum_g +=
                                        face_conductance_factor(vc, nc[axis], vn, tn[ni][axis]);
                                }
                            }
                            dst[li] = sum_g * k_h + diag_bc[gi];
                        }
                    }
                }
            });

        Self {
            k_h,
            diag_bc,
            rhs,
            diag_bc_f64,
            rhs_f64,
            diag_total,
            active_vol,
            abs_normal,
            boundary_patches,
            orphaned_bc_area_m2,
            redistributed_bc_area_m2,
        }
    }

    /// Total boundary area [m²] carried by active voxels for `region` (`None` = whole surface).
    pub fn carried_area_m2(&self, region: Option<u16>) -> f64 {
        self.boundary_patches
            .iter()
            .filter(|p| region_matches(region, p.region_id))
            .map(|p| p.area_m2)
            .sum()
    }

    /// Matrix-free operator application `y = A * x` on CPU (Rayon parallel over bricks).
    pub fn apply_cpu(&self, grid: &BrickGrid, x: &[f32], y: &mut [f32]) {
        let k_h = self.k_h;
        y.par_chunks_mut(BRICK_VOL)
            .enumerate()
            .for_each(|(bid, dst)| {
                let adj = &grid.brick_adj[bid];
                let mut tx_tile = [0.0f32; 1000];
                let mut tv = [0.0f32; 1000];
                let mut tn = [[0.0f32; 3]; 1000];
                load_tile_field_and_geom(
                    adj,
                    x,
                    &self.active_vol,
                    &self.abs_normal,
                    &mut tx_tile,
                    &mut tv,
                    &mut tn,
                );

                for lz in 0..BRICK_DIM {
                    let tz = lz + 1;
                    for ly in 0..BRICK_DIM {
                        let ty = ly + 1;
                        for lx in 0..BRICK_DIM {
                            let tx = lx + 1;
                            let li = local_index(lx, ly, lz);
                            let gi = bid * BRICK_VOL + li;
                            let ci = tile_index(tx, ty, tz);
                            let vc = tv[ci];
                            if vc <= 0.0 {
                                dst[li] = 0.0;
                                continue;
                            }
                            let xc = tx_tile[ci];
                            let nc = tn[ci];
                            let mut acc = 0.0f32;
                            let nbrs = [
                                (tile_index(tx - 1, ty, tz), 0usize),
                                (tile_index(tx + 1, ty, tz), 0usize),
                                (tile_index(tx, ty - 1, tz), 1usize),
                                (tile_index(tx, ty + 1, tz), 1usize),
                                (tile_index(tx, ty, tz - 1), 2usize),
                                (tile_index(tx, ty, tz + 1), 2usize),
                            ];
                            for (ni, axis) in nbrs {
                                let vn = tv[ni];
                                if vn > 0.0 {
                                    let g = face_conductance_factor(vc, nc[axis], vn, tn[ni][axis]);
                                    acc += g * (xc - tx_tile[ni]);
                                }
                            }
                            dst[li] = acc * k_h + self.diag_bc[gi] * xc;
                        }
                    }
                }
            });
    }

    /// `y = A * x` with the field, every sum and the boundary diagonal in `f64` (N-22). The
    /// conduction coefficients are the `f32` values [`Self::apply_cpu`] uses. The outer Krylov loop works on this, because in
    /// `f32` a row sum `g (x_c - x_n)` of temperatures near 300 K carries a relative error of
    /// about `1e-7 * T / dT`, which stalls the residual long before a tight tolerance.
    pub fn apply_cpu_f64(&self, grid: &BrickGrid, x: &[f64], y: &mut [f64]) {
        let k_h = self.k_h as f64;
        y.par_chunks_mut(BRICK_VOL)
            .enumerate()
            .for_each(|(bid, dst)| {
                let adj = &grid.brick_adj[bid];
                let mut tx_tile = [0.0f64; 1000];
                let mut tv = [0.0f32; 1000];
                let mut tn = [[0.0f32; 3]; 1000];
                load_tile_field_and_geom(
                    adj,
                    x,
                    &self.active_vol,
                    &self.abs_normal,
                    &mut tx_tile,
                    &mut tv,
                    &mut tn,
                );
                for lz in 0..BRICK_DIM {
                    let tz = lz + 1;
                    for ly in 0..BRICK_DIM {
                        let ty = ly + 1;
                        for lx in 0..BRICK_DIM {
                            let tx = lx + 1;
                            let li = local_index(lx, ly, lz);
                            let gi = bid * BRICK_VOL + li;
                            let ci = tile_index(tx, ty, tz);
                            let vc = tv[ci];
                            if vc <= 0.0 {
                                dst[li] = 0.0;
                                continue;
                            }
                            let xc = tx_tile[ci];
                            let nc = tn[ci];
                            let mut acc = 0.0f64;
                            let nbrs = [
                                (tile_index(tx - 1, ty, tz), 0usize),
                                (tile_index(tx + 1, ty, tz), 0usize),
                                (tile_index(tx, ty - 1, tz), 1usize),
                                (tile_index(tx, ty + 1, tz), 1usize),
                                (tile_index(tx, ty, tz - 1), 2usize),
                                (tile_index(tx, ty, tz + 1), 2usize),
                            ];
                            for (ni, axis) in nbrs {
                                let vn = tv[ni];
                                if vn > 0.0 {
                                    let g = face_conductance_factor(vc, nc[axis], vn, tn[ni][axis]);
                                    acc += g as f64 * (xc - tx_tile[ni]);
                                }
                            }
                            dst[li] = acc * k_h + self.diag_bc_f64[gi] * xc;
                        }
                    }
                }
            });
    }

    /// One damped Jacobi smoothing sweep: `u_out = u_in + omega * D^-1 * (rhs - A * u_in)`.
    pub fn jacobi_sweep_cpu(
        &self,
        grid: &BrickGrid,
        u_in: &[f32],
        rhs: &[f32],
        omega: f32,
        u_out: &mut [f32],
    ) {
        let mut au = vec![0.0f32; u_in.len()];
        self.apply_cpu(grid, u_in, &mut au);
        u_out.par_iter_mut().enumerate().for_each(|(i, dst)| {
            let d = self.diag_total[i];
            if d > 1e-20 {
                *dst = u_in[i] + omega * (rhs[i] - au[i]) / d;
            } else {
                *dst = 0.0;
            }
        });
    }
}

/// Resolve the face neighbour of voxel slot `i` in direction `(dx, dy, dz)` across bricks.
fn face_neighbor(grid: &BrickGrid, i: usize, dx: i32, dy: i32, dz: i32) -> Option<usize> {
    let bid = i / BRICK_VOL;
    let li = i % BRICK_VOL;
    let wrap = |l: i32| -> (usize, usize) {
        if l < 0 {
            (0, (l + BRICK_DIM as i32) as usize)
        } else if l >= BRICK_DIM as i32 {
            (2, (l - BRICK_DIM as i32) as usize)
        } else {
            (1, l as usize)
        }
    };
    let (bx, nx) = wrap((li % BRICK_DIM) as i32 + dx);
    let (by, ny) = wrap(((li / BRICK_DIM) % BRICK_DIM) as i32 + dy);
    let (bz, nz) = wrap((li / (BRICK_DIM * BRICK_DIM)) as i32 + dz);
    let nb = grid.brick_adj[bid][bz * 9 + by * 3 + bx];
    if nb == EMPTY_BRICK {
        None
    } else {
        Some(nb as usize * BRICK_VOL + local_index(nx, ny, nz))
    }
}

/// Attach every cut cell's exact boundary area to an active voxel (N-12).
///
/// An active cut cell (`vol_frac >= V_MIN`) carries its own area with `d_eff = 0.5 * v * h`.
/// A sliver cut cell (`vol_frac < V_MIN`) has no unknown, so its area is carried by the active
/// face neighbour lying furthest *inward* (along `-normal`); the conduction distance then spans
/// the recipient's half-thickness plus the sliver itself. Returns
/// `(patches, orphaned_area, redistributed_area)`.
fn collect_boundary_patches(
    grid: &BrickGrid,
    active_vol: &[f32],
) -> (Vec<BoundaryPatch>, f64, f64) {
    let h = grid.voxel_size as f64;
    let d_floor = 0.05 * h;
    let mut patches = Vec::new();
    let mut orphaned = 0.0f64;
    let mut redistributed = 0.0f64;
    const DIRS: [(i32, i32, i32); 6] = [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ];

    for i in 0..grid.total_voxel_slots() {
        let area = grid.surf_area[i] as f64;
        if area.is_nan() || area <= 0.0 {
            continue;
        }
        let region_id = unpack_region_id(grid.flags_region[i]);
        let v = grid.vol_frac[i] as f64;
        if active_vol[i] > 0.0 {
            patches.push(BoundaryPatch {
                voxel: i,
                area_m2: area,
                region_id,
                d_eff_m: (0.5 * v * h).max(d_floor),
                redistributed: false,
            });
            continue;
        }
        // Sliver cell: find the active face neighbour most aligned with the inward direction.
        let n = unpack_oct_normal(grid.surf_normal_oct[i]);
        let mut best: Option<(f32, usize)> = None;
        for (dx, dy, dz) in DIRS {
            let Some(j) = face_neighbor(grid, i, dx, dy, dz) else {
                continue;
            };
            if active_vol[j] <= 0.0 {
                continue;
            }
            let inward = -(n[0] * dx as f32 + n[1] * dy as f32 + n[2] * dz as f32);
            if best.is_none_or(|(b, _)| inward > b) {
                best = Some((inward, j));
            }
        }
        match best {
            Some((_, j)) => {
                redistributed += area;
                patches.push(BoundaryPatch {
                    voxel: j,
                    area_m2: area,
                    region_id,
                    d_eff_m: ((0.5 * active_vol[j] as f64 + v.max(0.0)) * h).max(d_floor),
                    redistributed: true,
                });
            }
            None => orphaned += area,
        }
    }
    (patches, orphaned, redistributed)
}

#[inline]
fn region_matches(bc_region: Option<u16>, voxel_region: u16) -> bool {
    match bc_region {
        None => true,
        Some(target) => target == voxel_region,
    }
}

fn load_tile_geom(
    adj: &[u32; 27],
    active_vol: &[f32],
    abs_normal: &[[f32; 3]],
    tv: &mut [f32; 1000],
    tn: &mut [[f32; 3]; 1000],
) {
    for tz in 0..10usize {
        let (dz, lz) = match tz {
            0 => (0, 7),
            9 => (2, 0),
            _ => (1, tz - 1),
        };
        for ty in 0..10usize {
            let (dy, ly) = match ty {
                0 => (0, 7),
                9 => (2, 0),
                _ => (1, ty - 1),
            };
            for tx in 0..10usize {
                let (dx, lx) = match tx {
                    0 => (0, 7),
                    9 => (2, 0),
                    _ => (1, tx - 1),
                };
                let nb = adj[dz * 9 + dy * 3 + dx];
                if nb != EMPTY_BRICK {
                    let src = nb as usize * BRICK_VOL + local_index(lx, ly, lz);
                    let ti = tile_index(tx, ty, tz);
                    tv[ti] = active_vol[src];
                    tn[ti] = abs_normal[src];
                }
            }
        }
    }
}

fn load_tile_field_and_geom<T: Copy>(
    adj: &[u32; 27],
    x: &[T],
    active_vol: &[f32],
    abs_normal: &[[f32; 3]],
    tx_tile: &mut [T; 1000],
    tv: &mut [f32; 1000],
    tn: &mut [[f32; 3]; 1000],
) {
    for tz in 0..10usize {
        let (dz, lz) = match tz {
            0 => (0, 7),
            9 => (2, 0),
            _ => (1, tz - 1),
        };
        for ty in 0..10usize {
            let (dy, ly) = match ty {
                0 => (0, 7),
                9 => (2, 0),
                _ => (1, ty - 1),
            };
            for tx in 0..10usize {
                let (dx, lx) = match tx {
                    0 => (0, 7),
                    9 => (2, 0),
                    _ => (1, tx - 1),
                };
                let nb = adj[dz * 9 + dy * 3 + dx];
                if nb != EMPTY_BRICK {
                    let src = nb as usize * BRICK_VOL + local_index(lx, ly, lz);
                    let ti = tile_index(tx, ty, tz);
                    tx_tile[ti] = x[src];
                    tv[ti] = active_vol[src];
                    tn[ti] = abs_normal[src];
                }
            }
        }
    }
}
