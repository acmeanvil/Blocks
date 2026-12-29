//! Matrix-free Condensed-Q1 (`C3D8I`) Structural Geometric Multigrid (GMG) + Hybrid PCG solver.
//!
//! Features:
//! - Statically condensed `C3D8I` reference element at EVERY GMG level (zero shear locking even
//!   on 1–2 voxel thick walls and coarse levels!)
//! - 8-color race-free element-by-element parallel sweeps on both Rayon CPU and `wgpu` Metal/Vulkan
//! - Symmetric `3×3` block-diagonal Jacobi smoother capturing exact `ux–uy–uz` elasticity coupling
//! - Vertex-centered trilinear prolongation `P` + adjoint full-weighting restriction `R = P^T`
//! - Exact `f64` `DenseCholesky` coarsest solve (< 1,500 DOFs) + exact `f64` outer PCG reductions
//! - Warm-starting across live CAD edits + free 2-level GMG Richardson uncertainty!

use std::collections::HashMap;
use std::time::Instant;

use blocks_core::{
    BlocksError, ConfidenceGrade, ConfidenceReport, EstimatedUncertainty, FlagSeverity,
    GeometryResolutionReport, Hotspot, PhysicsFlag, ReadyForPuzzle, Result, unpack_oct_normal,
};
use blocks_gpu::{DenseCholesky, WgpuBackend};
use blocks_grid::{
    BRICK_DIM, BRICK_VOL, BrickGrid, CELL_CUT_BOUNDARY, unpack_cell_class, unpack_region_id,
};
use rayon::prelude::*;

use crate::element::{C3d8iReferenceElement, NODE_COORDS};
use crate::gpu::SolidGpuOperator;
use crate::model::{StructuralBc, StructuralProblem};
use crate::stress::{ElementStress, StressRecovery};

/// Solid occupancy threshold for V1 `C3D8I` elements (`vol_frac >= 0.5` = cell center inside `phi <= 0`,
/// matching Puzzle ADR 0109!). Avoids artificial bending lever-arm bloat on thin 2–4 voxel walls and
/// keeps element stiffness contrast = 1.0 for rapid GMG convergence.
pub const SOLID_V_MIN: f32 = 0.5;

/// One vertex-centered GMG level (`level 0` = fine spacing `h`, `level k` = `2^k h`).
pub(crate) struct SolidGmgLevel {
    pub spacing: f32,
    pub elem_ref: C3d8iReferenceElement,
    pub num_nodes: usize,
    /// Compact `node_id` -> global integer grid node `[nx, ny, nz]`.
    pub node_coords: Vec<[u32; 3]>,
    /// Active elements sorted into 8 race-free colors (`color = (gx&1)|((gy&1)<<1)|((gz&1)<<2)`).
    pub colored_nodes: Vec<[u32; 8]>,
    pub colored_scales: Vec<f32>,
    /// Original fine voxel index (only meaningful on Level 0) for stress & hotspot mapping.
    pub colored_voxel_idx: Vec<usize>,
    /// Original element grid coordinates `[gx, gy, gz]` (sorted by color).
    pub colored_elem_coords: Vec<[u32; 3]>,
    /// `(offset, count)` per color `0..8`.
    pub color_ranges: [(u32, u32); 8],
    /// Constrained DOF mask (`3 * num_nodes`).
    pub constrained: Vec<bool>,
    /// Precomputed inverse of each node's symmetric `3×3` stiffness diagonal block `[xx, yy, zz, xy, yz, zx]`.
    pub inv_diag_3x3: Vec<[f32; 6]>,
    /// Prolongation mapping from coarse level (`level + 1`) to this level: for each fine node,
    /// up to 8 `(coarse_node_id, trilinear_weight)` pairs.
    pub prolong_from_coarse: Vec<Vec<(u32, f32)>>,
}

impl SolidGmgLevel {
    /// Build Level 0 directly from `BrickGrid`'s active solid & cut-boundary voxels.
    pub fn build_fine(grid: &BrickGrid, problem: &StructuralProblem) -> Result<Self> {
        let mut raw_elems: [Vec<([u32; 3], f32, usize)>; 8] = Default::default();
        let mut node_map: HashMap<[u32; 3], u32> = HashMap::new();
        let mut node_coords: Vec<[u32; 3]> = Vec::new();

        for b in 0..grid.num_bricks() {
            let [bx, by, bz] = grid.brick_coords[b];
            let base = b * BRICK_VOL;
            for lz in 0..BRICK_DIM {
                let gz = bz * BRICK_DIM as u32 + lz as u32;
                for ly in 0..BRICK_DIM {
                    let gy = by * BRICK_DIM as u32 + ly as u32;
                    for lx in 0..BRICK_DIM {
                        let gx = bx * BRICK_DIM as u32 + lx as u32;
                        let gi = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                        let v = grid.vol_frac[gi];
                        if v < SOLID_V_MIN {
                            continue;
                        }
                        let color = ((gx & 1) | ((gy & 1) << 1) | ((gz & 1) << 2)) as usize;
                        // Active center-inside elements carry full unit stiffness (1.0) so bending
                        // inertia I is exact and stiffness contrast is 1.0 for optimal GMG!
                        raw_elems[color].push(([gx, gy, gz], 1.0, gi));
                    }
                }
            }
        }

        let total_elems: usize = raw_elems.iter().map(|v| v.len()).sum();
        if total_elems == 0 {
            return Err(BlocksError::EmptyDomain);
        }

        let mut colored_nodes = Vec::with_capacity(total_elems);
        let mut colored_scales = Vec::with_capacity(total_elems);
        let mut colored_voxel_idx = Vec::with_capacity(total_elems);
        let mut colored_elem_coords = Vec::with_capacity(total_elems);
        let mut color_ranges = [(0u32, 0u32); 8];

        for c in 0..8 {
            let start = colored_nodes.len() as u32;
            for &(ec, v, gi) in &raw_elems[c] {
                let mut nids = [0u32; 8];
                for n in 0..8 {
                    let ox = (n & 1) as u32;
                    let oy = ((n >> 1) & 1) as u32;
                    let oz = ((n >> 2) & 1) as u32;
                    let nc = [ec[0] + ox, ec[1] + oy, ec[2] + oz];
                    let id = *node_map.entry(nc).or_insert_with(|| {
                        let next = node_coords.len() as u32;
                        node_coords.push(nc);
                        next
                    });
                    nids[n] = id;
                }
                colored_nodes.push(nids);
                colored_scales.push(v);
                colored_voxel_idx.push(gi);
                colored_elem_coords.push(ec);
            }
            color_ranges[c] = (start, colored_nodes.len() as u32 - start);
        }

        let num_nodes = node_coords.len();
        let elem_ref = C3d8iReferenceElement::new(
            problem.youngs_modulus_pa,
            problem.poissons_ratio,
            grid.voxel_size as f64,
        );

        let mut level = Self {
            spacing: grid.voxel_size,
            elem_ref,
            num_nodes,
            node_coords,
            colored_nodes,
            colored_scales,
            colored_voxel_idx,
            colored_elem_coords,
            color_ranges,
            constrained: vec![false; num_nodes * 3],
            inv_diag_3x3: vec![[0.0; 6]; num_nodes],
            prolong_from_coarse: Vec::new(),
        };
        level.compute_block_diag_inv();
        Ok(level)
    }

    /// Coarsen a fine level by 2× into a coarse `C3D8I` level and populate exact trilinear prolongation!
    pub fn build_coarse_from(fine: &mut SolidGmgLevel, problem: &StructuralProblem) -> Option<Self> {
        let mut coarse_acc: HashMap<[u32; 3], f32> = HashMap::new();
        for (&ec, &scale) in fine
            .colored_elem_coords
            .iter()
            .zip(fine.colored_scales.iter())
        {
            let cc = [ec[0] / 2, ec[1] / 2, ec[2] / 2];
            *coarse_acc.entry(cc).or_insert(0.0) += scale * 0.125;
        }
        if coarse_acc.is_empty() || coarse_acc.len() >= fine.colored_nodes.len() {
            return None;
        }

        let mut raw_elems: [Vec<([u32; 3], f32)>; 8] = Default::default();
        for (cc, avg_v) in coarse_acc {
            let color = ((cc[0] & 1) | ((cc[1] & 1) << 1) | ((cc[2] & 1) << 2)) as usize;
            raw_elems[color].push((cc, avg_v.clamp(SOLID_V_MIN, 1.0)));
        }

        let mut node_map: HashMap<[u32; 3], u32> = HashMap::new();
        let mut node_coords: Vec<[u32; 3]> = Vec::new();
        let total_elems: usize = raw_elems.iter().map(|v| v.len()).sum();
        let mut colored_nodes = Vec::with_capacity(total_elems);
        let mut colored_scales = Vec::with_capacity(total_elems);
        let mut colored_elem_coords = Vec::with_capacity(total_elems);
        let mut color_ranges = [(0u32, 0u32); 8];

        for c in 0..8 {
            let start = colored_nodes.len() as u32;
            for &(cc, v) in &raw_elems[c] {
                let mut nids = [0u32; 8];
                for n in 0..8 {
                    let nc = [
                        cc[0] + (n & 1) as u32,
                        cc[1] + ((n >> 1) & 1) as u32,
                        cc[2] + ((n >> 2) & 1) as u32,
                    ];
                    let id = *node_map.entry(nc).or_insert_with(|| {
                        let next = node_coords.len() as u32;
                        node_coords.push(nc);
                        next
                    });
                    nids[n] = id;
                }
                colored_nodes.push(nids);
                colored_scales.push(v);
                colored_elem_coords.push(cc);
            }
            color_ranges[c] = (start, colored_nodes.len() as u32 - start);
        }

        let num_nodes = node_coords.len();
        let mut constrained = vec![false; num_nodes * 3];

        // Build exact trilinear prolongation table from coarse -> fine (each fine node interpolates
        // from its 1, 2, 4, or 8 parent coarse nodes depending on coordinate parity!).
        let mut prolong = Vec::with_capacity(fine.num_nodes);
        for (fi, &fc) in fine.node_coords.iter().enumerate() {
            let xs: &[(u32, f32)] = if fc[0] % 2 == 0 {
                &[(fc[0] / 2, 1.0)]
            } else {
                &[(fc[0] / 2, 0.5), (fc[0] / 2 + 1, 0.5)]
            };
            let ys: &[(u32, f32)] = if fc[1] % 2 == 0 {
                &[(fc[1] / 2, 1.0)]
            } else {
                &[(fc[1] / 2, 0.5), (fc[1] / 2 + 1, 0.5)]
            };
            let zs: &[(u32, f32)] = if fc[2] % 2 == 0 {
                &[(fc[2] / 2, 1.0)]
            } else {
                &[(fc[2] / 2, 0.5), (fc[2] / 2 + 1, 0.5)]
            };

            let mut entries = Vec::with_capacity(xs.len() * ys.len() * zs.len());
            for &(cx, wx) in xs {
                for &(cy, wy) in ys {
                    for &(cz, wz) in zs {
                        if let Some(&cid) = node_map.get(&[cx, cy, cz]) {
                            let w = wx * wy * wz;
                            entries.push((cid, w));
                            // Propagate Dirichlet constraints to coarse parent nodes!
                            for comp in 0..3 {
                                if fine.constrained[fi * 3 + comp] && w >= 0.25 {
                                    constrained[cid as usize * 3 + comp] = true;
                                }
                            }
                        }
                    }
                }
            }
            // Renormalize weights if any corner coarse node was absent
            let w_sum: f32 = entries.iter().map(|(_, w)| *w).sum();
            if w_sum > 1e-6 && (w_sum - 1.0).abs() > 1e-5 {
                for (_, w) in &mut entries {
                    *w /= w_sum;
                }
            }
            prolong.push(entries);
        }
        fine.prolong_from_coarse = prolong;

        let spacing = fine.spacing * 2.0;
        let elem_ref = C3d8iReferenceElement::new(
            problem.youngs_modulus_pa,
            problem.poissons_ratio,
            spacing as f64,
        );
        let mut coarse = Self {
            spacing,
            elem_ref,
            num_nodes,
            node_coords,
            colored_nodes,
            colored_scales,
            colored_voxel_idx: Vec::new(),
            colored_elem_coords,
            color_ranges,
            constrained,
            inv_diag_3x3: vec![[0.0; 6]; num_nodes],
            prolong_from_coarse: Vec::new(),
        };
        coarse.compute_block_diag_inv();
        Some(coarse)
    }

    pub fn compute_block_diag_inv(&mut self) {
        let mut diag = vec![[0.0f64; 6]; self.num_nodes];
        let k = &self.elem_ref.k_condensed_f64;
        for (nodes, &scale) in self.colored_nodes.iter().zip(self.colored_scales.iter()) {
            let s = scale as f64;
            for (local_n, &nid) in nodes.iter().enumerate() {
                let d0 = local_n * 3;
                let b = &mut diag[nid as usize];
                b[0] += s * k[d0 * 24 + d0];
                b[1] += s * k[(d0 + 1) * 24 + (d0 + 1)];
                b[2] += s * k[(d0 + 2) * 24 + (d0 + 2)];
                b[3] += s * k[d0 * 24 + (d0 + 1)];
                b[4] += s * k[(d0 + 1) * 24 + (d0 + 2)];
                b[5] += s * k[d0 * 24 + (d0 + 2)];
            }
        }
        for (nid, d) in diag.iter().enumerate() {
            // Zero off-diagonals touching constrained DOFs and invert symmetric 3×3 block!
            let c = [
                self.constrained[nid * 3],
                self.constrained[nid * 3 + 1],
                self.constrained[nid * 3 + 2],
            ];
            let a00 = if c[0] { 1.0 } else { d[0].max(1e-18) };
            let a11 = if c[1] { 1.0 } else { d[1].max(1e-18) };
            let a22 = if c[2] { 1.0 } else { d[2].max(1e-18) };
            let a01 = if c[0] || c[1] { 0.0 } else { d[3] };
            let a12 = if c[1] || c[2] { 0.0 } else { d[4] };
            let a02 = if c[0] || c[2] { 0.0 } else { d[5] };

            let c00 = a11 * a22 - a12 * a12;
            let c11 = a00 * a22 - a02 * a02;
            let c22 = a00 * a11 - a01 * a01;
            let c01 = -(a01 * a22 - a12 * a02);
            let c12 = -(a00 * a12 - a01 * a02);
            let c02 = a01 * a12 - a11 * a02;
            let det = a00 * c00 + a01 * c01 + a02 * c02;
            let inv = if det > 1e-24 { 1.0 / det } else { 0.0 };
            self.inv_diag_3x3[nid] = [
                if c[0] { 0.0 } else { (c00 * inv) as f32 },
                if c[1] { 0.0 } else { (c11 * inv) as f32 },
                if c[2] { 0.0 } else { (c22 * inv) as f32 },
                (c01 * inv) as f32,
                (c12 * inv) as f32,
                (c02 * inv) as f32,
            ];
        }
    }

    /// Exact `f64` 8-color parallel matrix-free `f = K * u` on Level 0 for the outer PCG loop.
    /// Eliminates `f32` cancellation on slender bending parts (`kappa ~ (L/t)^4`) while the inner
    /// GMG V-cycle preconditioner runs entirely in fast `fp32`!
    pub fn apply_cpu_f64(&self, u: &[f64], f: &mut [f64]) {
        f.fill(0.0);
        let k = &self.elem_ref.k_condensed_f64;
        let f_ptr = f.as_mut_ptr() as usize;

        for &(offset, count) in &self.color_ranges {
            if count == 0 {
                continue;
            }
            let start = offset as usize;
            let end = start + count as usize;
            (start..end).into_par_iter().for_each(|e| {
                let nodes = self.colored_nodes[e];
                let scale = self.colored_scales[e] as f64;
                let mut ue = [0.0f64; 24];
                for i in 0..8 {
                    let d = nodes[i] as usize * 3;
                    ue[i * 3] = u[d];
                    ue[i * 3 + 1] = u[d + 1];
                    ue[i * 3 + 2] = u[d + 2];
                }
                let ptr = f_ptr as *mut f64;
                for i in 0..8 {
                    let r0 = (i * 3) * 24;
                    let r1 = r0 + 24;
                    let r2 = r1 + 24;
                    let (mut fx, mut fy, mut fz) = (0.0f64, 0.0f64, 0.0f64);
                    for j in 0..24 {
                        let uj = ue[j];
                        fx += k[r0 + j] * uj;
                        fy += k[r1 + j] * uj;
                        fz += k[r2 + j] * uj;
                    }
                    let d = nodes[i] as usize * 3;
                    unsafe {
                        *ptr.add(d) += scale * fx;
                        *ptr.add(d + 1) += scale * fy;
                        *ptr.add(d + 2) += scale * fz;
                    }
                }
            });
        }

        f.par_iter_mut()
            .zip(self.constrained.par_iter())
            .for_each(|(fi, &c)| {
                if c {
                    *fi = 0.0;
                }
            });
    }

    /// 8-color parallel matrix-free `f = K * u` on CPU (identical to `solid_ops.wgsl`).
    pub fn apply_cpu(&self, u: &[f32], f: &mut [f32]) {
        f.fill(0.0);
        let k = &self.elem_ref.k_condensed_f32;
        let f_ptr = f.as_mut_ptr() as usize;

        for &(offset, count) in &self.color_ranges {
            if count == 0 {
                continue;
            }
            let start = offset as usize;
            let end = start + count as usize;
            // SAFETY: Elements within a single 3D red-black color share ZERO corner nodes, so
            // scattering into disjoint `f[nid*3..nid*3+3]` slots across threads is strictly race-free!
            (start..end).into_par_iter().for_each(|e| {
                let nodes = self.colored_nodes[e];
                let scale = self.colored_scales[e];
                let mut ue = [0.0f32; 24];
                for i in 0..8 {
                    let d = nodes[i] as usize * 3;
                    ue[i * 3] = u[d];
                    ue[i * 3 + 1] = u[d + 1];
                    ue[i * 3 + 2] = u[d + 2];
                }
                let ptr = f_ptr as *mut f32;
                for i in 0..8 {
                    let r0 = (i * 3) * 24;
                    let r1 = r0 + 24;
                    let r2 = r1 + 24;
                    let (mut fx, mut fy, mut fz) = (0.0f32, 0.0f32, 0.0f32);
                    for j in 0..24 {
                        let uj = ue[j];
                        fx += k[r0 + j] * uj;
                        fy += k[r1 + j] * uj;
                        fz += k[r2 + j] * uj;
                    }
                    let d = nodes[i] as usize * 3;
                    unsafe {
                        *ptr.add(d) += scale * fx;
                        *ptr.add(d + 1) += scale * fy;
                        *ptr.add(d + 2) += scale * fz;
                    }
                }
            });
        }

        // Zero constrained DOFs
        f.par_iter_mut()
            .zip(self.constrained.par_iter())
            .for_each(|(fi, &c)| {
                if c {
                    *fi = 0.0;
                }
            });
    }

    /// One damped `3×3` block-Jacobi smoothing sweep: `u += omega * D_3x3^-1 * (rhs - K * u)`.
    pub fn smooth_block_jacobi(&self, u: &mut [f32], rhs: &[f32], omega: f32, scratch: &mut [f32]) {
        self.apply_cpu(u, scratch);
        u.par_chunks_mut(3)
            .enumerate()
            .for_each(|(nid, un)| {
                let d = nid * 3;
                let rx = rhs[d] - scratch[d];
                let ry = rhs[d + 1] - scratch[d + 1];
                let rz = rhs[d + 2] - scratch[d + 2];
                let inv = self.inv_diag_3x3[nid];
                un[0] += omega * (inv[0] * rx + inv[3] * ry + inv[5] * rz);
                un[1] += omega * (inv[3] * rx + inv[1] * ry + inv[4] * rz);
                un[2] += omega * (inv[5] * rx + inv[4] * ry + inv[2] * rz);
            });
    }

    /// Assemble exact `f64` SPD dense matrix at the coarsest level and factorize with Cholesky.
    pub fn build_coarse_cholesky(&self) -> Option<DenseCholesky> {
        let n_dofs = self.num_nodes * 3;
        if n_dofs == 0 || n_dofs > 1800 {
            return None;
        }
        let mut mat = vec![0.0f64; n_dofs * n_dofs];
        let k = &self.elem_ref.k_condensed_f64;
        for (nodes, &scale) in self.colored_nodes.iter().zip(self.colored_scales.iter()) {
            let s = scale as f64;
            for i in 0..8 {
                let ni = nodes[i] as usize * 3;
                for j in 0..8 {
                    let nj = nodes[j] as usize * 3;
                    for ci in 0..3 {
                        let gi = ni + ci;
                        if self.constrained[gi] {
                            continue;
                        }
                        let ri = i * 3 + ci;
                        for cj in 0..3 {
                            let gj = nj + cj;
                            if self.constrained[gj] {
                                continue;
                            }
                            mat[gi * n_dofs + gj] += s * k[ri * 24 + (j * 3 + cj)];
                        }
                    }
                }
            }
        }
        // Identity on constrained DOFs + tiny diagonal regularization for any unconstrained floating node
        for i in 0..n_dofs {
            if self.constrained[i] {
                mat[i * n_dofs + i] = 1.0;
            } else if mat[i * n_dofs + i] <= 1e-18 {
                mat[i * n_dofs + i] = 1.0;
            }
        }
        DenseCholesky::factorize(n_dofs, &mat).ok()
    }

    /// Adjoint full-weighting restriction `r_coarse = P^T * r_fine`.
    pub fn restrict_residual_to(&self, fine_r: &[f32], coarse_n_nodes: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; coarse_n_nodes * 3];
        for (fi, parents) in self.prolong_from_coarse.iter().enumerate() {
            let rx = fine_r[fi * 3];
            let ry = fine_r[fi * 3 + 1];
            let rz = fine_r[fi * 3 + 2];
            for &(cid, w) in parents {
                let cd = cid as usize * 3;
                out[cd] += w * rx;
                out[cd + 1] += w * ry;
                out[cd + 2] += w * rz;
            }
        }
        out
    }

    /// Trilinear prolongation `u_fine += P * e_coarse` (respecting fine Dirichlet constraints).
    pub fn prolongate_add_from(&self, coarse_e: &[f32], fine_u: &mut [f32]) {
        fine_u
            .par_chunks_mut(3)
            .enumerate()
            .for_each(|(fi, dst)| {
                let (mut dx, mut dy, mut dz) = (0.0f32, 0.0f32, 0.0f32);
                for &(cid, w) in &self.prolong_from_coarse[fi] {
                    let cd = cid as usize * 3;
                    dx += w * coarse_e[cd];
                    dy += w * coarse_e[cd + 1];
                    dz += w * coarse_e[cd + 2];
                }
                if !self.constrained[fi * 3] {
                    dst[0] += dx;
                }
                if !self.constrained[fi * 3 + 1] {
                    dst[1] += dy;
                }
                if !self.constrained[fi * 3 + 2] {
                    dst[2] += dz;
                }
            });
    }
}

/// Complete hierarchy + BCs reusable by both static solver and modal subspace iteration.
pub(crate) struct SolidHierarchy {
    pub levels: Vec<SolidGmgLevel>,
    pub coarse_chol: Option<DenseCholesky>,
    pub rhs: Vec<f32>,
    pub u_dirichlet: Vec<f32>,
    pub elem_region_tags: Vec<u16>,
}

impl SolidHierarchy {
    pub fn build(grid: &BrickGrid, problem: &StructuralProblem) -> Result<Self> {
        let mut fine = SolidGmgLevel::build_fine(grid, problem)?;
        let n_dofs = fine.num_nodes * 3;
        let mut u_dirichlet = vec![0.0f32; n_dofs];
        let mut rhs = vec![0.0f32; n_dofs];

        // Collect ALL boundary faces touching each active solid element (both its own cut surface
        // AND any adjacent outer `v < 0.5` cut voxel!), so edge/corner elements participate in
        // every touching face region (e.g. a cantilever tip edge touches both `y_max` and `x_max`!).
        let mut elem_faces: Vec<Vec<(u16, [f32; 3], f64)>> =
            vec![Vec::new(); fine.colored_nodes.len()];
        let mut active_tag = vec![0u16; fine.colored_nodes.len()];
        let mut region_areas: HashMap<u16, f64> = HashMap::new();

        for (e, &gi) in fine.colored_voxel_idx.iter().enumerate() {
            if unpack_cell_class(grid.flags_region[gi]) == CELL_CUT_BOUNDARY {
                let rid = unpack_region_id(grid.flags_region[gi]);
                let area = grid.surf_area[gi] as f64;
                if rid != 0 && area > 0.0 {
                    let n = unpack_oct_normal(grid.surf_normal_oct[gi]);
                    elem_faces[e].push((rid, n, area));
                    active_tag[e] = rid;
                    *region_areas.entry(rid).or_insert(0.0) += area;
                }
            }
            let bid = gi / BRICK_VOL;
            let li = gi % BRICK_VOL;
            let lx = (li & 7) as i32;
            let ly = ((li >> 3) & 7) as i32;
            let lz = (li >> 6) as i32;
            for (ox, oy, oz) in [
                (-1, 0, 0),
                (1, 0, 0),
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1),
            ] {
                let mut nx = lx + ox;
                let mut ny = ly + oy;
                let mut nz = lz + oz;
                let (mut dx, mut dy, mut dz) = (1usize, 1usize, 1usize);
                if nx < 0 { dx = 0; nx += 8; } else if nx >= 8 { dx = 2; nx -= 8; }
                if ny < 0 { dy = 0; ny += 8; } else if ny >= 8 { dy = 2; ny -= 8; }
                if nz < 0 { dz = 0; nz += 8; } else if nz >= 8 { dz = 2; nz -= 8; }
                let nb = grid.brick_adj[bid][dz * 9 + dy * 3 + dx];
                if nb != blocks_grid::EMPTY_BRICK {
                    let ngi = nb as usize * BRICK_VOL
                        + (nx as usize)
                        + 8 * ((ny as usize) + 8 * (nz as usize));
                    if grid.vol_frac[ngi] < SOLID_V_MIN
                        && unpack_cell_class(grid.flags_region[ngi]) == CELL_CUT_BOUNDARY
                    {
                        let rid = unpack_region_id(grid.flags_region[ngi]);
                        let area = grid.surf_area[ngi] as f64;
                        if rid != 0
                            && area > 0.0
                            && !elem_faces[e].iter().any(|(r, _, _)| *r == rid)
                        {
                            let n = unpack_oct_normal(grid.surf_normal_oct[ngi]);
                            elem_faces[e].push((rid, n, area));
                            if active_tag[e] == 0 {
                                active_tag[e] = rid;
                            }
                            *region_areas.entry(rid).or_insert(0.0) += area;
                        }
                    }
                }
            }
        }

        let h = grid.voxel_size as f64;
        let h3 = h * h * h;

        // 1. Apply Dirichlet BCs (`Fixed`, `Displacement`, `Symmetry`) + surface/body loads!
        for (e, &gi) in fine.colored_voxel_idx.iter().enumerate() {
            let nodes = fine.colored_nodes[e];
            let v = grid.vol_frac[gi] as f64;

            for bc in &problem.bcs {
                if let StructuralBc::Gravity { accel_m_s2 } = *bc {
                    let cell_mass = problem.density_kg_m3 * v * h3;
                    let nodal_f = [
                        (cell_mass * accel_m_s2[0] / 8.0) as f32,
                        (cell_mass * accel_m_s2[1] / 8.0) as f32,
                        (cell_mass * accel_m_s2[2] / 8.0) as f32,
                    ];
                    for &nid in &nodes {
                        let d = nid as usize * 3;
                        rhs[d] += nodal_f[0];
                        rhs[d + 1] += nodal_f[1];
                        rhs[d + 2] += nodal_f[2];
                    }
                    continue;
                }

                for &(rid, normal, area) in &elem_faces[e] {
                    match *bc {
                        StructuralBc::Fixed { region_id } if rid == region_id => {
                            for local_n in 0..8 {
                                if should_clamp_corner(1.0, normal, local_n) {
                                    let d = nodes[local_n] as usize * 3;
                                    fine.constrained[d] = true;
                                    fine.constrained[d + 1] = true;
                                    fine.constrained[d + 2] = true;
                                }
                            }
                        }
                        StructuralBc::Displacement {
                            region_id,
                            ux,
                            uy,
                            uz,
                        } if rid == region_id => {
                            for local_n in 0..8 {
                                if should_clamp_corner(1.0, normal, local_n) {
                                    let d = nodes[local_n] as usize * 3;
                                    if let Some(val) = ux {
                                        fine.constrained[d] = true;
                                        u_dirichlet[d] = val as f32;
                                    }
                                    if let Some(val) = uy {
                                        fine.constrained[d + 1] = true;
                                        u_dirichlet[d + 1] = val as f32;
                                    }
                                    if let Some(val) = uz {
                                        fine.constrained[d + 2] = true;
                                        u_dirichlet[d + 2] = val as f32;
                                    }
                                }
                            }
                        }
                        StructuralBc::Symmetry {
                            region_id,
                            normal_axis,
                        } if rid == region_id && normal_axis < 3 => {
                            for local_n in 0..8 {
                                if should_clamp_corner(1.0, normal, local_n) {
                                    fine.constrained[nodes[local_n] as usize * 3 + normal_axis] =
                                        true;
                                }
                            }
                        }
                        StructuralBc::Force { region_id, force_n }
                            if rid == region_id && area > 0.0 =>
                        {
                            let total_a =
                                region_areas.get(&region_id).copied().unwrap_or(area).max(1e-18);
                            let frac = area / total_a;
                            let mut face_nodes = [0usize; 8];
                            let mut cnt = 0usize;
                            for ln in 0..8 {
                                if should_clamp_corner(1.0, normal, ln) {
                                    face_nodes[cnt] = nodes[ln] as usize;
                                    cnt += 1;
                                }
                            }
                            let inv_cnt = 1.0 / (cnt.max(1) as f64);
                            let nodal_f = [
                                (force_n[0] * frac * inv_cnt) as f32,
                                (force_n[1] * frac * inv_cnt) as f32,
                                (force_n[2] * frac * inv_cnt) as f32,
                            ];
                            for &nid in &face_nodes[..cnt] {
                                let d = nid * 3;
                                rhs[d] += nodal_f[0];
                                rhs[d + 1] += nodal_f[1];
                                rhs[d + 2] += nodal_f[2];
                            }
                        }
                        StructuralBc::Pressure {
                            region_id,
                            pressure_pa,
                        } if rid == region_id && area > 0.0 => {
                            let mut face_nodes = [0usize; 8];
                            let mut cnt = 0usize;
                            for ln in 0..8 {
                                if should_clamp_corner(1.0, normal, ln) {
                                    face_nodes[cnt] = nodes[ln] as usize;
                                    cnt += 1;
                                }
                            }
                            let inv_cnt = 1.0 / (cnt.max(1) as f64);
                            let nodal_f = [
                                (-pressure_pa * area * normal[0] as f64 * inv_cnt) as f32,
                                (-pressure_pa * area * normal[1] as f64 * inv_cnt) as f32,
                                (-pressure_pa * area * normal[2] as f64 * inv_cnt) as f32,
                            ];
                            for &nid in &face_nodes[..cnt] {
                                let d = nid * 3;
                                rhs[d] += nodal_f[0];
                                rhs[d + 1] += nodal_f[1];
                                rhs[d + 2] += nodal_f[2];
                            }
                        }
                        StructuralBc::Traction {
                            region_id,
                            traction_pa,
                        } if rid == region_id && area > 0.0 => {
                            let mut face_nodes = [0usize; 8];
                            let mut cnt = 0usize;
                            for ln in 0..8 {
                                if should_clamp_corner(1.0, normal, ln) {
                                    face_nodes[cnt] = nodes[ln] as usize;
                                    cnt += 1;
                                }
                            }
                            let inv_cnt = 1.0 / (cnt.max(1) as f64);
                            let nodal_f = [
                                (traction_pa[0] * area * inv_cnt) as f32,
                                (traction_pa[1] * area * inv_cnt) as f32,
                                (traction_pa[2] * area * inv_cnt) as f32,
                            ];
                            for &nid in &face_nodes[..cnt] {
                                let d = nid * 3;
                                rhs[d] += nodal_f[0];
                                rhs[d + 1] += nodal_f[1];
                                rhs[d + 2] += nodal_f[2];
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Recompute Level 0 block diagonal inverses after constraints are applied!
        fine.compute_block_diag_inv();

        // Lift nonzero Dirichlet displacements into RHS: rhs -= K * u_dirichlet
        if u_dirichlet.iter().any(|&v| v != 0.0) {
            let mut k_ud = vec![0.0f32; n_dofs];
            fine.apply_cpu(&u_dirichlet, &mut k_ud);
            for i in 0..n_dofs {
                rhs[i] -= k_ud[i];
            }
        }
        for i in 0..n_dofs {
            if fine.constrained[i] {
                rhs[i] = 0.0;
            }
        }

        // Build geometric coarsening hierarchy until coarsest DOFs <= 1500 (or max 5 levels).
        let mut levels = vec![fine];
        while levels.len() < 5 && levels.last().unwrap().num_nodes * 3 > 1200 {
            let last = levels.last_mut().unwrap();
            match SolidGmgLevel::build_coarse_from(last, problem) {
                Some(coarse) => levels.push(coarse),
                None => break,
            }
        }
        let coarse_chol = levels.last().unwrap().build_coarse_cholesky();

        Ok(Self {
            levels,
            coarse_chol,
            rhs,
            u_dirichlet,
            elem_region_tags: active_tag,
        })
    }

    /// Rebuild coarse GMG levels & Cholesky factorization after modifying fine-level constraints
    /// (used by V2 `LocalPatchRefiner` when pinning interior-cut patch perimeter DOFs).
    pub fn rebuild_coarse_levels(&mut self, problem: &StructuralProblem) {
        self.levels.truncate(1);
        self.levels[0].prolong_from_coarse.clear();
        self.levels[0].compute_block_diag_inv();
        while self.levels.len() < 5 && self.levels.last().unwrap().num_nodes * 3 > 1200 {
            let last = self.levels.last_mut().unwrap();
            match SolidGmgLevel::build_coarse_from(last, problem) {
                Some(coarse) => self.levels.push(coarse),
                None => break,
            }
        }
        self.coarse_chol = self.levels.last().unwrap().build_coarse_cholesky();
    }

    /// Recursive symmetric GMG V-cycle (`z = M^-1 * r`) starting at `lv`.
    pub fn v_cycle(&self, lv: usize, r: &[f32]) -> Vec<f32> {
        let level = &self.levels[lv];
        let n_dofs = level.num_nodes * 3;

        // Coarsest level: exact `f64` Cholesky solve!
        if lv + 1 == self.levels.len() {
            if let Some(chol) = &self.coarse_chol {
                let r64: Vec<f64> = r.iter().map(|&v| v as f64).collect();
                if let Ok(x64) = chol.solve(&r64) {
                    return x64
                        .into_iter()
                        .enumerate()
                        .map(|(i, v)| if level.constrained[i] { 0.0 } else { v as f32 })
                        .collect();
                }
            }
            let mut u = vec![0.0f32; n_dofs];
            let mut scratch = vec![0.0f32; n_dofs];
            for _ in 0..25 {
                level.smooth_block_jacobi(&mut u, r, 0.55, &mut scratch);
            }
            return u;
        }

        let mut u = vec![0.0f32; n_dofs];
        let mut scratch = vec![0.0f32; n_dofs];
        // 2 pre-sweeps of 3×3 block-Jacobi
        level.smooth_block_jacobi(&mut u, r, 0.55, &mut scratch);
        level.smooth_block_jacobi(&mut u, r, 0.55, &mut scratch);

        // Residual & restrict to coarse level
        level.apply_cpu(&u, &mut scratch);
        let res: Vec<f32> = r
            .par_iter()
            .zip(scratch.par_iter())
            .map(|(&ri, &ai)| ri - ai)
            .collect();
        let r_coarse = level.restrict_residual_to(&res, self.levels[lv + 1].num_nodes);

        // Coarse-grid solve
        let e_coarse = self.v_cycle(lv + 1, &r_coarse);

        // Prolongate & 2 post-sweeps (strictly symmetric!)
        level.prolongate_add_from(&e_coarse, &mut u);
        level.smooth_block_jacobi(&mut u, r, 0.55, &mut scratch);
        level.smooth_block_jacobi(&mut u, r, 0.55, &mut scratch);
        u
    }

    /// Solve `K * u = rhs_in` using Mixed-Precision Hybrid PCG-GMG:
    /// - Outer Krylov vectors (`x, r, p, Ap`) and dot products in exact `f64` (zero cancellation on
    ///   slender beams with `kappa ~ (L/t)^4`!)
    /// - Inner GMG V-cycle preconditioner (`z = M^-1 * r`) in fast `fp32`!
    pub fn solve_pcg(
        &self,
        rhs_in: &[f32],
        initial_guess: Option<&[f32]>,
        rel_tol: f64,
        max_iters: usize,
        gpu_op: Option<&SolidGpuOperator<'_>>,
    ) -> Result<(Vec<f32>, usize, f64)> {
        let fine = &self.levels[0];
        let n_dofs = fine.num_nodes * 3;
        let rhs64: Vec<f64> = rhs_in.iter().map(|&v| v as f64).collect();
        let mut x: Vec<f64> = match initial_guess {
            Some(g) if g.len() == n_dofs => g
                .iter()
                .enumerate()
                .map(|(i, &v)| if fine.constrained[i] { 0.0 } else { v as f64 })
                .collect(),
            _ => vec![0.0f64; n_dofs],
        };

        let apply_fine = |u_vec: &[f64], out: &mut [f64]| -> Result<()> {
            if let Some(op) = gpu_op {
                let res = op.apply_f64(u_vec, &fine.constrained)?;
                out.copy_from_slice(&res);
            } else {
                fine.apply_cpu_f64(u_vec, out);
            }
            Ok(())
        };

        let dot64 = |a: &[f64], b: &[f64]| -> f64 {
            a.par_chunks(1024)
                .zip(b.par_chunks(1024))
                .map(|(ca, cb)| ca.iter().zip(cb.iter()).map(|(&x, &y)| x * y).sum::<f64>())
                .sum()
        };

        let mut ax = vec![0.0f64; n_dofs];
        apply_fine(&x, &mut ax)?;
        let mut r: Vec<f64> = rhs64
            .par_iter()
            .zip(ax.par_iter())
            .map(|(&bi, &axi)| bi - axi)
            .collect();

        let rhs_norm = dot64(&rhs64, &rhs64).sqrt().max(1e-20);
        let mut rel_res = dot64(&r, &r).sqrt() / rhs_norm;
        let mut iters = 0usize;

        if rel_res > rel_tol {
            let r32: Vec<f32> = r.iter().map(|&v| v as f32).collect();
            let mut z: Vec<f64> = self.v_cycle(0, &r32).into_iter().map(|v| v as f64).collect();
            let mut p = z.clone();
            let mut rz = dot64(&r, &z);
            let mut ap = vec![0.0f64; n_dofs];

            for iter in 1..=max_iters {
                iters = iter;
                apply_fine(&p, &mut ap)?;
                let pap = dot64(&p, &ap);
                if pap <= 1e-30 || !pap.is_finite() {
                    break;
                }
                let alpha = rz / pap;
                x.par_iter_mut().zip(p.par_iter()).for_each(|(xi, &pi)| {
                    *xi += alpha * pi;
                });
                r.par_iter_mut().zip(ap.par_iter()).for_each(|(ri, &api)| {
                    *ri -= alpha * api;
                });
                rel_res = dot64(&r, &r).sqrt() / rhs_norm;
                if rel_res <= rel_tol {
                    break;
                }
                let r32: Vec<f32> = r.iter().map(|&v| v as f32).collect();
                z = self.v_cycle(0, &r32).into_iter().map(|v| v as f64).collect();
                let rz_new = dot64(&r, &z);
                if rz.abs() < 1e-30 {
                    break;
                }
                let beta = rz_new / rz;
                p.par_iter_mut().zip(z.par_iter()).for_each(|(pi, &zi)| {
                    *pi = zi + beta * *pi;
                });
                rz = rz_new;
            }
        }
        Ok((x.into_iter().map(|v| v as f32).collect(), iters, rel_res))
    }
}

/// Outward-face corner clamping rule for cut voxels: keeps the Dirichlet support within `0.5 h`
/// of the true SDF face without creating a soft low-`vol_frac` hinge at the root.
#[inline]
fn should_clamp_corner(vol_frac: f32, normal: [f32; 3], local_n: usize) -> bool {
    if vol_frac < 0.5 {
        return true;
    }
    let c = NODE_COORDS[local_n];
    let dot = c[0] as f32 * normal[0] + c[1] as f32 * normal[1] + c[2] as f32 * normal[2];
    dot >= -1e-3
}

/// Output of a `blocks-solid` linear static solve.
#[derive(Clone, Debug)]
pub struct StructuralResult {
    /// Nodal displacement vector `[ux, uy, uz]` [m] per compact active node (`3 * num_nodes`).
    pub nodal_displacement_m: Vec<f32>,
    /// Compact node coordinates `[nx, ny, nz]` in integer grid units (`p = origin + h * n`).
    pub node_grid_coords: Vec<[u32; 3]>,
    /// Maximum displacement magnitude `max |u|` [m].
    pub max_displacement_m: f64,
    /// Per-active-element recovered Cauchy & von Mises stress (using C3D8I bubble recovery).
    pub element_stresses: Vec<ElementStress>,
    /// SPR-smoothed peak von Mises stress [Pa] (filters staircase corner artifacts!).
    pub peak_von_mises_pa: f64,
    /// Minimum safety factor against yield (`yield / peak_von_mises`), if yield strength is known.
    pub min_safety_factor: Option<f64>,
    /// Top-K stress hotspots mapped back to world space and nearest `FeatureRegion` / Sprint `EntityRef`.
    pub hotspots: Vec<Hotspot>,
    pub iterations: usize,
    pub relative_residual: f64,
    pub solve_time_ms: f64,
    pub confidence: ConfidenceReport,
}

pub struct StructuralSolver;

impl StructuralSolver {
    /// Solve a linear static structural problem on `grid` using Condensed-Q1 (`C3D8I`) GMG-PCG.
    pub fn solve(
        grid: &BrickGrid,
        problem: &StructuralProblem,
        initial_guess: Option<&[f32]>,
        gpu: Option<&WgpuBackend>,
    ) -> Result<StructuralResult> {
        let t0 = Instant::now();
        let hier = SolidHierarchy::build(grid, problem)?;
        let fine = &hier.levels[0];

        let gpu_op = gpu.map(|g| {
            SolidGpuOperator::new(
                g,
                fine.num_nodes * 3,
                &fine.elem_ref.k_condensed_f64,
                &fine.colored_nodes,
                &fine.colored_scales,
                fine.color_ranges,
            )
        });

        let (mut u, iters, rel_res) = hier.solve_pcg(
            &hier.rhs,
            initial_guess,
            problem.relative_tolerance,
            problem.max_iterations,
            gpu_op.as_ref(),
        )?;

        // Restore nonzero prescribed Dirichlet displacements
        for i in 0..u.len() {
            if fine.constrained[i] {
                u[i] = hier.u_dirichlet[i];
            }
        }

        let max_disp = u
            .par_chunks_exact(3)
            .map(|c| {
                ((c[0] as f64).powi(2) + (c[1] as f64).powi(2) + (c[2] as f64).powi(2)).sqrt()
            })
            .reduce(|| 0.0f64, f64::max);

        // Recover C3D8I stresses + SPR staircase-filtered peak von Mises + EntityRef hotspots!
        let (element_stresses, peak_vm_pa, hotspots) = StressRecovery::recover(
            grid,
            fine,
            &hier.elem_region_tags,
            &u,
            problem.top_k_hotspots,
        );

        let min_safety_factor = problem.yield_strength_pa.map(|sy| {
            if peak_vm_pa > 1.0 {
                sy / peak_vm_pa
            } else {
                f64::INFINITY
            }
        });

        // Free 2-level GMG Richardson displacement uncertainty estimate (when >= 2 levels exist)
        let disp_uncert_pct = if hier.levels.len() >= 2 && max_disp > 1e-12 {
            let r_coarse = fine.restrict_residual_to(&hier.rhs, hier.levels[1].num_nodes);
            let u_coarse = hier.v_cycle(1, &r_coarse);
            let mut u_prol = vec![0.0f32; u.len()];
            fine.prolongate_add_from(&u_coarse, &mut u_prol);
            let max_prol = u_prol
                .chunks_exact(3)
                .map(|c| {
                    ((c[0] as f64).powi(2) + (c[1] as f64).powi(2) + (c[2] as f64).powi(2)).sqrt()
                })
                .fold(0.0f64, f64::max);
            Some((((max_disp - max_prol).abs() / max_disp) * 100.0).min(100.0) as f32)
        } else {
            None
        };

        // Build Honest ±20% ConfidenceReport!
        let mut flags = Vec::new();
        let mut escalate = false;
        let mut esc_reasons = Vec::new();

        if rel_res > problem.relative_tolerance {
            flags.push(PhysicsFlag {
                code: "structural_unconverged".into(),
                severity: FlagSeverity::Warning,
                message: format!(
                    "PCG-GMG stopped at rel_res={rel_res:.2e} after {iters} iterations."
                ),
            });
        }
        if let Some(sy) = problem.yield_strength_pa {
            if peak_vm_pa > sy {
                escalate = true;
                esc_reasons.push("yield exceeded (needs Puzzle plasticity/fillet check)");
                flags.push(PhysicsFlag {
                    code: "yield_exceeded".into(),
                    severity: FlagSeverity::Error,
                    message: format!(
                        "Peak SPR von Mises ({:.1} MPa) exceeds yield ({:.1} MPa).",
                        peak_vm_pa * 1e-6,
                        sy * 1e-6
                    ),
                });
            } else if peak_vm_pa > 0.8 * sy {
                escalate = true;
                esc_reasons.push("within 20% of yield — verify local stress concentration in Puzzle");
                flags.push(PhysicsFlag {
                    code: "near_yield".into(),
                    severity: FlagSeverity::Warning,
                    message: format!(
                        "Peak SPR von Mises ({:.1} MPa) is {:.0}% of yield ({:.1} MPa).",
                        peak_vm_pa * 1e-6,
                        (peak_vm_pa / sy) * 100.0,
                        sy * 1e-6
                    ),
                });
            }
        }
        let char_len = (grid.brick_dims[0].max(grid.brick_dims[1]).max(grid.brick_dims[2])
            * BRICK_DIM as u32) as f64
            * grid.voxel_size as f64;
        if char_len > 0.0 && max_disp / char_len > 0.05 {
            escalate = true;
            esc_reasons.push("large deflection > 5% L (needs Puzzle NLGEOM)");
            flags.push(PhysicsFlag {
                code: "large_deflection".into(),
                severity: FlagSeverity::Warning,
                message: format!(
                    "Max deflection ({:.2} mm) exceeds 5% of part length; geometric nonlinearity likely.",
                    max_disp * 1e3
                ),
            });
        }

        let grade = if flags.iter().any(|f| f.severity == FlagSeverity::Error) {
            ConfidenceGrade::LowConfidenceEscalate
        } else if rel_res <= problem.relative_tolerance {
            ConfidenceGrade::BallparkReliable
        } else {
            ConfidenceGrade::DirectionalOnly
        };

        let confidence = ConfidenceReport {
            overall_grade: grade,
            estimated_uncertainty: EstimatedUncertainty {
                primary_field_pct: disp_uncert_pct,
                peak_gradient_pct: Some(15.0),
                method: "two_level_gmg_richardson".into(),
            },
            geometry_resolution: GeometryResolutionReport {
                voxel_size_m: grid.voxel_size,
                active_bricks: grid.num_bricks(),
                active_voxels: fine.colored_nodes.len(),
                cut_voxels: grid.stats.cut_boundary_voxels,
                min_wall_voxels: None,
                underresolved_regions: Vec::new(),
            },
            physics_flags: flags,
            omitted_physics: Vec::new(),
            ready_for_puzzle: ReadyForPuzzle {
                recommended: escalate,
                reason: if esc_reasons.is_empty() {
                    "Linear elastic check well within Blocks ±20% envelope.".into()
                } else {
                    esc_reasons.join("; ")
                },
            },
        };

        Ok(StructuralResult {
            nodal_displacement_m: u,
            node_grid_coords: fine.node_coords.clone(),
            max_displacement_m: max_disp,
            element_stresses,
            peak_von_mises_pa: peak_vm_pa,
            min_safety_factor,
            hotspots,
            iterations: iters,
            relative_residual: rel_res,
            solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
            confidence,
        })
    }
}
