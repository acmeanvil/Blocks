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
    /// Total system diagonal `A_ii` (internal conduction + `diag_bc`) for Jacobi / Chebyshev smoothing.
    pub diag_total: Vec<f32>,
    /// Active solid voxel mask (`1.0` if active else `0.0`), length = `num_bricks * 512`.
    pub active_vol: Vec<f32>,
    /// Per-voxel absolute normal components packed for fast orientation-aware face conductance.
    pub abs_normal: Vec<[f32; 3]>,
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
pub fn face_conductance_factor(
    vi: f32,
    ni_abs_axis: f32,
    vj: f32,
    nj_abs_axis: f32,
) -> f32 {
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
    pub fn build(
        grid: &BrickGrid,
        problem: &ThermalProblem,
        prev_temp: Option<&[f32]>,
    ) -> Self {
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

        active_vol
            .par_iter_mut()
            .zip(abs_normal.par_iter_mut())
            .zip(diag_bc.par_iter_mut())
            .zip(rhs.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((av, an), dbc), b))| {
                let v = grid.vol_frac[i];
                if v < V_MIN {
                    return;
                }
                *av = v;
                let fr = grid.flags_region[i];
                let class = unpack_cell_class(fr);
                let rid = unpack_region_id(fr);
                if class == CELL_CUT_BOUNDARY {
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

                let area = grid.surf_area[i] as f64;
                for bc in &problem.bcs {
                    match *bc {
                        ThermalBc::HeatGeneration { q_w_m3 } => {
                            r_acc += q_w_m3 * (v as f64) * h3;
                        }
                        ThermalBc::Convection {
                            region_id,
                            h_w_m2k,
                            t_inf_k,
                        } => {
                            if area > 0.0 && region_matches(region_id, rid) {
                                let g = h_w_m2k * area;
                                d_acc += g;
                                r_acc += g * t_inf_k;
                            }
                        }
                        ThermalBc::HeatFlux { region_id, q_w_m2 } => {
                            if area > 0.0 && region_matches(region_id, rid) {
                                r_acc += q_w_m2 * area;
                            }
                        }
                        ThermalBc::Temperature { region_id, temp_k } => {
                            if area > 0.0 && region_matches(region_id, rid) {
                                // Exact centroid-to-wall conduction distance d_eff = 0.5 * v_e * h
                                let d_eff = (0.5 * (v as f64) * (h as f64)).max(0.05 * h as f64);
                                let g_dir = k * area / d_eff;
                                d_acc += g_dir;
                                r_acc += g_dir * temp_k;
                            }
                        }
                    }
                }

                *dbc = d_acc as f32;
                *b = r_acc as f32;
            });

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
                                    sum_g += face_conductance_factor(vc, nc[axis], vn, tn[ni][axis]);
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
            diag_total,
            active_vol,
            abs_normal,
        }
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
        u_out
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, dst)| {
                let d = self.diag_total[i];
                if d > 1e-20 {
                    *dst = u_in[i] + omega * (rhs[i] - au[i]) / d;
                } else {
                    *dst = 0.0;
                }
            });
    }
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

fn load_tile_field_and_geom(
    adj: &[u32; 27],
    x: &[f32],
    active_vol: &[f32],
    abs_normal: &[[f32; 3]],
    tx_tile: &mut [f32; 1000],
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
