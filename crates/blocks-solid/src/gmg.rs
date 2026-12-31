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
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use blocks_core::{
    BlocksError, ConfidenceReport, EstimatedUncertainty, Hotspot, PhysicsFlag, Result,
    check_cancelled, ensure_finite_f32, ensure_finite_scalar, is_converged, is_unconverged,
    progress, unpack_oct_normal,
};
use blocks_gpu::{DenseCholesky, WgpuBackend};
use blocks_grid::{
    BRICK_DIM, BRICK_VOL, BrickGrid, CELL_CUT_BOUNDARY, unpack_cell_class, unpack_region_id,
};
use rayon::prelude::*;

use crate::element::{C3d8iReferenceElement, NODE_COORDS};
use crate::gpu::SolidGpuOperator;
use crate::model::{StructuralBc, StructuralProblem};
use crate::stress::{ElementStress, RecoveredStress, StressRecovery};

/// Solid occupancy threshold for V1 `C3D8I` elements (`vol_frac >= 0.5` = cell center inside `phi <= 0`,
/// matching Puzzle ADR 0109!). Avoids artificial bending lever-arm bloat on thin 2–4 voxel walls and
/// keeps element stiffness contrast = 1.0 for rapid GMG convergence.
pub const SOLID_V_MIN: f32 = 0.5;

/// Largest coarsest-level system solved exactly by dense `f64` Cholesky.
pub const COARSE_CHOLESKY_MAX_DOFS: usize = 1800;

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
    pub fn build_coarse_from(
        fine: &mut SolidGmgLevel,
        problem: &StructuralProblem,
    ) -> Option<Self> {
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

    /// Sum of the internal force `(K u)_i` over the constrained DOFs, per axis, in `f64`.
    /// (`apply_cpu_f64` zeroes exactly those rows, so the reaction needs its own pass.)
    pub fn constrained_internal_force(&self, u: &[f32]) -> [f64; 3] {
        let k = &self.elem_ref.k_condensed_f64;
        (0..self.colored_nodes.len())
            .into_par_iter()
            .map(|e| {
                let nodes = self.colored_nodes[e];
                let mut any = false;
                for &nid in &nodes {
                    let d = nid as usize * 3;
                    any |=
                        self.constrained[d] || self.constrained[d + 1] || self.constrained[d + 2];
                }
                let mut out = [0.0f64; 3];
                if !any {
                    return out;
                }
                let scale = self.colored_scales[e] as f64;
                let mut ue = [0.0f64; 24];
                for i in 0..8 {
                    let d = nodes[i] as usize * 3;
                    for a in 0..3 {
                        ue[i * 3 + a] = u[d + a] as f64;
                    }
                }
                for i in 0..8 {
                    let d = nodes[i] as usize * 3;
                    for a in 0..3 {
                        if !self.constrained[d + a] {
                            continue;
                        }
                        let row = (i * 3 + a) * 24;
                        let mut f = 0.0f64;
                        for j in 0..24 {
                            f += k[row + j] * ue[j];
                        }
                        out[a] += scale * f;
                    }
                }
                out
            })
            .reduce(
                || [0.0f64; 3],
                |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
            )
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
        u.par_chunks_mut(3).enumerate().for_each(|(nid, un)| {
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

    /// Like [`Self::build_coarse_cholesky`] but reports *why* no exact coarse solve is available
    /// (too many DOFs, or the factorisation failed because the coarse matrix is not SPD).
    pub fn build_coarse_cholesky_reported(&self) -> (Option<DenseCholesky>, Option<String>) {
        let n_dofs = self.num_nodes * 3;
        if n_dofs == 0 {
            return (None, Some("coarsest level has no DOFs".into()));
        }
        if n_dofs > COARSE_CHOLESKY_MAX_DOFS {
            return (
                None,
                Some(format!(
                    "{n_dofs} coarse DOFs exceed the {COARSE_CHOLESKY_MAX_DOFS}-DOF dense Cholesky limit"
                )),
            );
        }
        match self.build_coarse_cholesky() {
            Some(c) => (Some(c), None),
            None => (
                None,
                Some("dense Cholesky factorisation failed (coarse stiffness is not positive definite)".into()),
            ),
        }
    }

    /// Assemble exact `f64` SPD dense matrix at the coarsest level and factorize with Cholesky.
    pub fn build_coarse_cholesky(&self) -> Option<DenseCholesky> {
        let n_dofs = self.num_nodes * 3;
        if n_dofs == 0 || n_dofs > COARSE_CHOLESKY_MAX_DOFS {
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
            if self.constrained[i] || mat[i * n_dofs + i] <= 1e-18 {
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
        fine_u.par_chunks_mut(3).enumerate().for_each(|(fi, dst)| {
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
    /// Tagged boundary area [m^2] attached to active elements, per region id, at this `h`.
    pub region_areas: HashMap<u16, f64>,
    /// Surface area [m^2] per region id that the pressure/traction assembly found under exposed
    /// element faces: the sum of `h^2 * (n . e_face)` over those faces, each counted once.
    pub load_areas: HashMap<u16, f64>,
    /// Total external load [N] assembled from every force, pressure, traction and gravity
    /// load, including the part that landed on constrained DOFs (which goes straight into the
    /// support and never enters `rhs`).
    pub applied_force_n: [f64; 3],
    /// The part of `applied_force_n` that landed on constrained DOFs.
    pub constrained_ext_load_n: [f64; 3],
    /// Solid volume [m^3] of sliver cut cells (centre outside the body, so no element) whose
    /// weight was carried by a neighbouring element, and the volume that had no element next
    /// to it and so carries no gravity load.
    pub sliver_volume_carried_m3: f64,
    pub sliver_volume_orphaned_m3: f64,
    /// Why the coarsest level is not solved exactly (`None` = exact `f64` Cholesky is in use).
    pub coarse_fallback_reason: Option<String>,
    /// Set when a factorised coarse Cholesky solve failed at run time and Jacobi was used instead.
    pub coarse_solve_failed: AtomicBool,
}

/// A pressure/traction region must have at least this share of its tagged cut-surface area
/// under exposed element faces, otherwise most of it sits on walls thinner than the grid can
/// represent and the solve is refused.
pub const MIN_LOAD_AREA_COVERAGE: f64 = 0.5;

/// How much better (in `n . e_face`) a neighbouring cut voxel must face an exposed element
/// face than the voxel the face looks into before it decides the face's region instead.
const EDGE_RETAG_MARGIN: f64 = 0.25;

/// The six element faces as `(axis, outward sign)`.
const ELEMENT_FACES: [(usize, i32); 6] = [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)];

/// Voxel slot at offset `(ox, oy, oz)` (each in `-1..=1`) from slot `gi`, across brick borders.
fn neighbor_voxel(grid: &BrickGrid, gi: usize, ox: i32, oy: i32, oz: i32) -> Option<usize> {
    let bid = gi / BRICK_VOL;
    let li = gi % BRICK_VOL;
    let mut l = [
        (li & 7) as i32 + ox,
        ((li >> 3) & 7) as i32 + oy,
        (li >> 6) as i32 + oz,
    ];
    let mut d = [1usize; 3];
    for a in 0..3 {
        if l[a] < 0 {
            d[a] = 0;
            l[a] += 8;
        } else if l[a] >= 8 {
            d[a] = 2;
            l[a] -= 8;
        }
    }
    let nb = grid.brick_adj[bid][d[2] * 9 + d[1] * 3 + d[0]];
    (nb != blocks_grid::EMPTY_BRICK)
        .then(|| nb as usize * BRICK_VOL + l[0] as usize + 8 * (l[1] as usize + 8 * l[2] as usize))
}

/// Outcome of the outer PCG loop.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PcgOutcome {
    pub iterations: usize,
    pub relative_residual: f64,
    /// `true` when the supplied initial guess had the right length, was finite and was used.
    pub warm_start_used: bool,
}

impl SolidHierarchy {
    pub fn build(grid: &BrickGrid, problem: &StructuralProblem) -> Result<Self> {
        let mut fine = SolidGmgLevel::build_fine(grid, problem)?;
        let n_dofs = fine.num_nodes * 3;
        let mut u_dirichlet = vec![0.0f32; n_dofs];
        // External loads are accumulated in f64 (N-22): a load vector summed in f32 from many
        // face and cell contributions loses the last digits of its own total.
        let mut rhs = vec![0.0f64; n_dofs];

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

        // Area-conservative surface loads (N-11). The discrete body is the set of active
        // elements; its boundary is the set of element faces with no active element behind
        // them, and each such face belongs to exactly one region (the tag of the cut voxel it
        // looks into, or of its own voxel when the surface passes through that). Summing over
        // those faces is the discrete divergence theorem: `sum h^2 e_face` is the region's
        // exact vector area and `sum h^2 (n . e_face)` its scalar area, on oblique and curved
        // faces alike, with every face counted once and the load placed on the body the solver
        // actually has (no spurious moment from area lumped onto a neighbour). `elem_faces`
        // above deliberately lets an element see every touching region (needed for supports)
        // and so counts some areas twice and drops others; it is not used here.
        let needs_surface_loads = problem.bcs.iter().any(|bc| {
            // Supports use the same face ownership (below), so that the rim of a supported
            // face is held however the grid happened to tag the edge voxels.
            matches!(
                bc,
                StructuralBc::Pressure { .. }
                    | StructuralBc::Traction { .. }
                    | StructuralBc::Fixed { .. }
                    | StructuralBc::Displacement { .. }
                    | StructuralBc::Symmetry { .. }
            )
        });
        // Per element: (region id, face index into `ELEMENT_FACES`, `n . e_face`).
        let mut elem_loads: Vec<Vec<(u16, u8, f64)>> = Vec::new();
        let mut load_areas: HashMap<u16, f64> = HashMap::new();
        if needs_surface_loads {
            elem_loads = vec![Vec::new(); fine.colored_nodes.len()];
            let mut is_active = vec![false; grid.total_voxel_slots()];
            for &gi in &fine.colored_voxel_idx {
                is_active[gi] = true;
            }
            let tagged_cut = |gi: usize| {
                (unpack_cell_class(grid.flags_region[gi]) == CELL_CUT_BOUNDARY
                    && grid.surf_area[gi] > 0.0)
                    .then(|| {
                        (
                            unpack_region_id(grid.flags_region[gi]),
                            unpack_oct_normal(grid.surf_normal_oct[gi]),
                        )
                    })
            };
            let h2 = grid.voxel_size as f64 * grid.voxel_size as f64;
            for (e, &gi) in fine.colored_voxel_idx.iter().enumerate() {
                for (f, &(axis, sign)) in ELEMENT_FACES.iter().enumerate() {
                    let mut o = [0i32; 3];
                    o[axis] = sign;
                    let beyond = neighbor_voxel(grid, gi, o[0], o[1], o[2]);
                    if beyond.is_some_and(|ngi| is_active[ngi]) {
                        continue;
                    }
                    // The surface this face stands in for: the cut voxel it looks into, else
                    // the element's own cut voxel.
                    let direct = beyond
                        .and_then(tagged_cut)
                        .filter(|&(rid, _)| rid != 0)
                        .or_else(|| tagged_cut(gi).filter(|&(rid, _)| rid != 0));
                    let facing = |n: [f32; 3]| sign as f64 * n[axis] as f64;
                    let mut best = direct.map(|(rid, n)| (rid, facing(n)));
                    // A cut voxel on an edge of the part holds two surfaces but one tag and one
                    // normal. When that tag belongs to the surface facing the other way, the
                    // face would lose its load (or take the neighbouring face's): along every
                    // edge of a loaded face that is half a voxel row of area. So a cut voxel
                    // around it whose region faces this way distinctly better decides instead,
                    // whatever its tag, including "untagged".
                    //
                    // Each region present among the cut voxels around the face is scored by how
                    // its voxels there face this way on average; the voxel's own normal alone
                    // does not settle it, because an edge voxel's normal can belong to one
                    // surface and its tag to the other.
                    let base = beyond.unwrap_or(gi);
                    let mut scores: Vec<(u16, f64, u32)> = Vec::new();
                    for oz in -1i32..=1 {
                        for oy in -1i32..=1 {
                            for ox in -1i32..=1 {
                                let Some((rid, n)) =
                                    neighbor_voxel(grid, base, ox, oy, oz).and_then(tagged_cut)
                                else {
                                    continue;
                                };
                                let a = facing(n);
                                if a.is_nan() {
                                    continue;
                                }
                                match scores.iter_mut().find(|s| s.0 == rid) {
                                    Some(s) => {
                                        s.1 += a;
                                        s.2 += 1;
                                    }
                                    None => scores.push((rid, a, 1)),
                                }
                            }
                        }
                    }
                    // How far the direct voxel's tag can be trusted to face this way: no more
                    // than its region does on average around the face.
                    let credible = best.map_or(0.0, |(rid, own)| {
                        scores
                            .iter()
                            .find(|s| s.0 == rid)
                            .map_or(own, |s| own.min(s.1 / s.2 as f64))
                            .max(0.0)
                    });
                    let floor = credible + EDGE_RETAG_MARGIN;
                    let mut better: Option<(u16, f64)> = None;
                    for from in [beyond, Some(gi)].into_iter().flatten() {
                        // The eight neighbours in the plane of the face (the diagonal ones
                        // matter at a corner of the part, where both edge neighbours are
                        // themselves edge voxels).
                        let (t1, t2) = ((axis + 1) % 3, (axis + 2) % 3);
                        for (s1, s2) in [
                            (-1i32, 0i32),
                            (1, 0),
                            (0, -1),
                            (0, 1),
                            (-1, -1),
                            (-1, 1),
                            (1, -1),
                            (1, 1),
                        ] {
                            let mut q = [0i32; 3];
                            q[t1] = s1;
                            q[t2] = s2;
                            let Some((rid, n)) = neighbor_voxel(grid, from, q[0], q[1], q[2])
                                .filter(|&c| !is_active[c] || c == gi || from == gi)
                                .and_then(tagged_cut)
                            else {
                                continue;
                            };
                            // Another voxel of the same region says nothing new, and a
                            // candidate is believed no further than its own region faces this
                            // way on average here.
                            if best.is_some_and(|(r, _)| r == rid) {
                                continue;
                            }
                            let a = scores
                                .iter()
                                .find(|s| s.0 == rid)
                                .map_or(facing(n), |s| facing(n).min(s.1 / s.2 as f64));
                            // Edge neighbours are tried first, so a diagonal one only wins
                            // when it faces this way strictly better.
                            if a > floor && better.is_none_or(|(_, b)| a > b) {
                                better = Some((rid, a));
                            }
                        }
                    }
                    if let Some(b) = better {
                        best = Some(b);
                    }
                    let Some((rid, along)) = best.filter(|&(rid, _)| rid != 0) else {
                        continue;
                    };
                    // `along` uses the normal of the voxel that owns the tag. (Averaging it with
                    // the normal across the face would remove a bias of about h / 4r in the
                    // scalar area of a curved face, but blends in the neighbouring face at every
                    // edge of a flat one, which is the commoner and larger error.)
                    if along.is_nan() || along <= 1e-3 {
                        continue;
                    }
                    elem_loads[e].push((rid, f as u8, along));
                    *load_areas.entry(rid).or_insert(0.0) += h2 * along;
                }
            }
        }

        // Gravity on sliver cut cells: a cut cell whose centre is outside the body has no
        // element, but its solid volume has weight. It is carried by the element next to it
        // that lies furthest inward, so the total weight is the weight of the whole part.
        let has_gravity = problem
            .bcs
            .iter()
            .any(|bc| matches!(bc, StructuralBc::Gravity { .. }));
        let mut extra_vol: Vec<f64> = Vec::new();
        let (mut sliver_volume_carried_m3, mut sliver_volume_orphaned_m3) = (0.0f64, 0.0f64);
        if has_gravity {
            extra_vol = vec![0.0f64; fine.colored_nodes.len()];
            let mut elem_of_slot: HashMap<usize, u32> = HashMap::new();
            for (e, &gi) in fine.colored_voxel_idx.iter().enumerate() {
                elem_of_slot.insert(gi, e as u32);
            }
            let cell_vol = (grid.voxel_size as f64).powi(3);
            for gi in 0..grid.total_voxel_slots() {
                let v = grid.vol_frac[gi];
                if v.is_nan() || v <= 0.0 || v >= SOLID_V_MIN {
                    continue;
                }
                let n = unpack_oct_normal(grid.surf_normal_oct[gi]);
                // Face neighbours first; a sliver on an edge or corner of the part has none
                // and is carried by the element across the edge or the corner.
                let mut best: Option<(u8, f32, u32)> = None;
                for oz in -1i32..=1 {
                    for oy in -1i32..=1 {
                        for ox in -1i32..=1 {
                            let rank = (ox.abs() + oy.abs() + oz.abs()) as u8;
                            if rank == 0 {
                                continue;
                            }
                            let Some(e) = neighbor_voxel(grid, gi, ox, oy, oz)
                                .and_then(|ngi| elem_of_slot.get(&ngi).copied())
                            else {
                                continue;
                            };
                            let inward = -(n[0] * ox as f32 + n[1] * oy as f32 + n[2] * oz as f32)
                                / (rank as f32).sqrt();
                            if best.is_none_or(|(r, b, _)| rank < r || (rank == r && inward > b)) {
                                best = Some((rank, inward, e));
                            }
                        }
                    }
                }
                let best = best.map(|(_, a, e)| (a, e));
                match best {
                    Some((_, e)) => {
                        extra_vol[e as usize] += v as f64;
                        sliver_volume_carried_m3 += v as f64 * cell_vol;
                    }
                    None => sliver_volume_orphaned_m3 += v as f64 * cell_vol,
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
                    let carried = extra_vol.get(e).copied().unwrap_or(0.0);
                    let cell_mass = problem.density_kg_m3 * (v + carried) * h3;
                    let nodal_f = [
                        cell_mass * accel_m_s2[0] / 8.0,
                        cell_mass * accel_m_s2[1] / 8.0,
                        cell_mass * accel_m_s2[2] / 8.0,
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
                            let total_a = region_areas
                                .get(&region_id)
                                .copied()
                                .unwrap_or(area)
                                .max(1e-18);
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
                                force_n[0] * frac * inv_cnt,
                                force_n[1] * frac * inv_cnt,
                                force_n[2] * frac * inv_cnt,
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

            // Pressure and traction on the element's exposed faces (see `elem_loads`), and
            // supports on the same faces. A cut voxel on an edge of the part carries one tag;
            // when that tag is the neighbouring face's, the voxel-tag pass above leaves the rim
            // row of a supported face free and the support comes out softer on some
            // orientations than on others. The exposed faces owned by the region hold it.
            if let Some(loads) = elem_loads.get(e) {
                let face_area = h * h;
                for &(rid, f, along) in loads {
                    let (axis, sign) = ELEMENT_FACES[f as usize];
                    // Only a face that mostly faces the supported surface (not a step riser
                    // of a staircased one seen edge-on).
                    if along >= 0.5 {
                        for bc in &problem.bcs {
                            let (fix, vals): ([bool; 3], [Option<f64>; 3]) = match *bc {
                                StructuralBc::Fixed { region_id } if rid == region_id => {
                                    ([true; 3], [None; 3])
                                }
                                StructuralBc::Displacement {
                                    region_id,
                                    ux,
                                    uy,
                                    uz,
                                } if rid == region_id => {
                                    ([ux.is_some(), uy.is_some(), uz.is_some()], [ux, uy, uz])
                                }
                                StructuralBc::Symmetry {
                                    region_id,
                                    normal_axis,
                                } if rid == region_id && normal_axis < 3 => {
                                    let mut fx = [false; 3];
                                    fx[normal_axis] = true;
                                    (fx, [None; 3])
                                }
                                _ => continue,
                            };
                            for ln in 0..8 {
                                if NODE_COORDS[ln][axis] * sign as f64 > 0.0 {
                                    let d = nodes[ln] as usize * 3;
                                    for a in 0..3 {
                                        if fix[a] {
                                            fine.constrained[d + a] = true;
                                            if let Some(val) = vals[a] {
                                                u_dirichlet[d + a] = val as f32;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for bc in &problem.bcs {
                        let force = match *bc {
                            StructuralBc::Pressure {
                                region_id,
                                pressure_pa,
                            } if rid == region_id => {
                                let mut v = [0.0f64; 3];
                                v[axis] = -pressure_pa * face_area * sign as f64;
                                v
                            }
                            StructuralBc::Traction {
                                region_id,
                                traction_pa,
                            } if rid == region_id => {
                                let w = face_area * along;
                                [traction_pa[0] * w, traction_pa[1] * w, traction_pa[2] * w]
                            }
                            _ => continue,
                        };
                        for ln in 0..8 {
                            if NODE_COORDS[ln][axis] * sign as f64 > 0.0 {
                                let d = nodes[ln] as usize * 3;
                                rhs[d] += 0.25 * force[0];
                                rhs[d + 1] += 0.25 * force[1];
                                rhs[d + 2] += 0.25 * force[2];
                            }
                        }
                    }
                }
            }
        }

        // Recompute Level 0 block diagonal inverses after constraints are applied!
        fine.compute_block_diag_inv();

        // Totals of the external load, before anything is removed at the supports.
        let mut applied_force_n = [0.0f64; 3];
        let mut constrained_ext_load_n = [0.0f64; 3];
        for (i, &v) in rhs.iter().enumerate() {
            applied_force_n[i % 3] += v;
            if fine.constrained[i] {
                constrained_ext_load_n[i % 3] += v;
            }
        }

        // Lift nonzero Dirichlet displacements into RHS: rhs -= K * u_dirichlet. `apply_cpu_f64`
        // masks constrained rows, which are zeroed below anyway.
        if u_dirichlet.iter().any(|&v| v != 0.0) {
            let ud64: Vec<f64> = u_dirichlet.iter().map(|&v| v as f64).collect();
            let mut k_ud = vec![0.0f64; n_dofs];
            fine.apply_cpu_f64(&ud64, &mut k_ud);
            for i in 0..n_dofs {
                rhs[i] -= k_ud[i];
            }
        }
        for i in 0..n_dofs {
            if fine.constrained[i] {
                rhs[i] = 0.0;
            }
        }
        let rhs: Vec<f32> = rhs.into_iter().map(|v| v as f32).collect();

        // Build geometric coarsening hierarchy until coarsest DOFs <= 1500 (or max 5 levels).
        let mut levels = vec![fine];
        while levels.len() < 5 && levels.last().unwrap().num_nodes * 3 > 1200 {
            let last = levels.last_mut().unwrap();
            match SolidGmgLevel::build_coarse_from(last, problem) {
                Some(coarse) => levels.push(coarse),
                None => break,
            }
        }
        let (coarse_chol, coarse_fallback_reason) =
            levels.last().unwrap().build_coarse_cholesky_reported();

        Ok(Self {
            levels,
            coarse_chol,
            rhs,
            u_dirichlet,
            elem_region_tags: active_tag,
            region_areas,
            load_areas,
            applied_force_n,
            constrained_ext_load_n,
            sliver_volume_carried_m3,
            sliver_volume_orphaned_m3,
            coarse_fallback_reason,
            coarse_solve_failed: AtomicBool::new(false),
        })
    }

    /// Total support reaction [N]: the sum over constrained DOFs of `K u - f_ext`, with `u` the
    /// full displacement including prescribed values. For a converged solve it balances
    /// `applied_force_n`.
    pub fn reaction_force_n(&self, u: &[f32]) -> [f64; 3] {
        let mut r = self.levels[0].constrained_internal_force(u);
        for a in 0..3 {
            r[a] -= self.constrained_ext_load_n[a];
        }
        r
    }

    /// Flags about how the loads were assembled (never silent about dropped weight).
    pub fn load_flags(&self) -> Vec<PhysicsFlag> {
        let mut flags = Vec::new();
        let total = self.sliver_volume_carried_m3 + self.sliver_volume_orphaned_m3;
        if self.sliver_volume_orphaned_m3 > 1e-3 * total.max(1e-300)
            && self.sliver_volume_orphaned_m3 > 0.0
        {
            flags.push(PhysicsFlag::warning(
                "gravity_volume_dropped",
                format!(
                    "{:.3e} m^3 of solid sits in isolated sliver cells with no element next to it and carries no gravity load.",
                    self.sliver_volume_orphaned_m3
                ),
            ));
        }
        flags
    }

    /// Flag describing a degraded coarse solve, if any (N-18: never degrade silently).
    pub fn coarse_fallback_flag(&self) -> Option<PhysicsFlag> {
        let runtime_failed = self.coarse_solve_failed.load(Ordering::Relaxed);
        let reason = match (&self.coarse_fallback_reason, runtime_failed) {
            (Some(r), _) => r.clone(),
            (None, true) => "coarse Cholesky back-substitution failed at run time".to_string(),
            (None, false) => return None,
        };
        Some(PhysicsFlag::warning(
            "coarse_solver_fallback",
            format!(
                "Coarsest multigrid level ({} DOFs) is smoothed with 25 Jacobi sweeps instead of an exact solve: {reason}. Convergence is slower and may stall.",
                self.levels.last().map_or(0, |l| l.num_nodes * 3)
            ),
        ))
    }

    /// Pre-solve well-posedness checks (N-4). Fails with `BlocksError::IllPosed` when:
    /// - a boundary condition names a region with zero tagged area on active elements at this `h`;
    /// - no Dirichlet constraint was applied, or the applied constraints leave a rigid-body
    ///   mode (translation or rotation) of the model unrestrained;
    /// - `require_load` and the assembled load vector plus prescribed displacements are all zero.
    ///
    /// Limitation: rigid-body restraint is checked for the model as a whole, not per connected
    /// component; a disconnected floating piece surfaces as a non-converged (escalated) solve.
    pub fn ensure_well_posed(
        &self,
        grid: &BrickGrid,
        problem: &StructuralProblem,
        require_load: bool,
    ) -> Result<()> {
        let region_name = |rid: u16| -> String {
            grid.regions
                .iter()
                .find(|r| r.id == rid)
                .map(|r| format!("'{}' (id {rid})", r.name))
                .unwrap_or_else(|| format!("id {rid}"))
        };
        for bc in &problem.bcs {
            let (kind, rid) = match *bc {
                StructuralBc::Fixed { region_id } => ("fixed", region_id),
                StructuralBc::Displacement {
                    region_id,
                    ux,
                    uy,
                    uz,
                } => {
                    if ux.is_none() && uy.is_none() && uz.is_none() {
                        return Err(BlocksError::IllPosed(format!(
                            "displacement on region {} constrains no axis",
                            region_name(region_id)
                        )));
                    }
                    ("displacement", region_id)
                }
                StructuralBc::Symmetry {
                    region_id,
                    normal_axis,
                } => {
                    if normal_axis >= 3 {
                        return Err(BlocksError::InvalidParameter(format!(
                            "symmetry normal_axis {normal_axis} must be 0, 1 or 2"
                        )));
                    }
                    ("symmetry", region_id)
                }
                StructuralBc::Force { region_id, .. } => ("force", region_id),
                StructuralBc::Pressure { region_id, .. } => ("pressure", region_id),
                StructuralBc::Traction { region_id, .. } => ("traction", region_id),
                StructuralBc::Gravity { .. } => continue,
            };
            if matches!(
                bc,
                StructuralBc::Pressure { .. } | StructuralBc::Traction { .. }
            ) {
                let applied = self.load_areas.get(&rid).copied().unwrap_or(0.0);
                let tagged = grid.region_surface_area(rid);
                if tagged > 0.0 && (applied.is_nan() || applied < MIN_LOAD_AREA_COVERAGE * tagged) {
                    return Err(BlocksError::IllPosed(format!(
                        "{kind} on region {}: only {:.0}% of its surface ({applied:.4e} of {tagged:.4e} m^2) has a solid element under it at voxel size {:.4e} m, so the load cannot be applied in full; refine the grid",
                        region_name(rid),
                        100.0 * applied / tagged,
                        grid.voxel_size
                    )));
                }
            }
            let area = self.region_areas.get(&rid).copied().unwrap_or(0.0);
            if area.is_nan() || area <= 0.0 {
                return Err(BlocksError::IllPosed(format!(
                    "{kind} boundary condition targets region {} which resolves to zero tagged surface voxels at voxel size {:.4e} m; refine the grid or fix the selection",
                    region_name(rid),
                    grid.voxel_size
                )));
            }
        }

        let fine = &self.levels[0];
        if !fine.constrained.iter().any(|&c| c) {
            return Err(BlocksError::IllPosed(
                "structural model has no displacement constraint (fixed/displacement/symmetry); the stiffness matrix is singular".into(),
            ));
        }
        if let Some(mode) = unrestrained_rigid_mode(fine) {
            return Err(BlocksError::IllPosed(format!(
                "the displacement constraints leave a rigid-body mode free ({mode}); add supports so the body cannot translate or rotate"
            )));
        }
        if require_load
            && !self.rhs.iter().any(|&v| v != 0.0)
            && !self.u_dirichlet.iter().any(|&v| v != 0.0)
        {
            return Err(BlocksError::IllPosed(
                "the assembled load vector is zero and no non-zero displacement is prescribed; nothing loads the model".into(),
            ));
        }
        ensure_finite_f32("structural load vector", &self.rhs)?;
        ensure_finite_f32("prescribed displacements", &self.u_dirichlet)?;
        Ok(())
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
        let (chol, reason) = self.levels.last().unwrap().build_coarse_cholesky_reported();
        self.coarse_chol = chol;
        self.coarse_fallback_reason = reason;
    }

    /// Recursive symmetric GMG V-cycle (`z = M^-1 * r`) starting at `lv`.
    pub fn v_cycle(&self, lv: usize, r: &[f32]) -> Vec<f32> {
        let level = &self.levels[lv];
        let n_dofs = level.num_nodes * 3;

        // Coarsest level: exact `f64` Cholesky solve!
        if lv + 1 == self.levels.len() {
            if let Some(chol) = &self.coarse_chol {
                let r64: Vec<f64> = r.iter().map(|&v| v as f64).collect();
                match chol.solve(&r64) {
                    Ok(x64) if x64.iter().all(|v| v.is_finite()) => {
                        return x64
                            .into_iter()
                            .enumerate()
                            .map(|(i, v)| if level.constrained[i] { 0.0 } else { v as f32 })
                            .collect();
                    }
                    _ => self.coarse_solve_failed.store(true, Ordering::Relaxed),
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
        cancel: Option<&AtomicBool>,
    ) -> Result<(Vec<f32>, PcgOutcome)> {
        let fine = &self.levels[0];
        let n_dofs = fine.num_nodes * 3;
        ensure_finite_f32("PCG right-hand side", rhs_in)?;
        let rhs64: Vec<f64> = rhs_in.iter().map(|&v| v as f64).collect();
        // A warm guess is used only when it matches this system and is finite; otherwise it is
        // discarded and the caller is told so (`warm_start_used = false`).
        let usable_guess =
            initial_guess.filter(|g| g.len() == n_dofs && g.iter().all(|v| v.is_finite()));
        let warm_start_used = usable_guess.is_some();
        let mut x: Vec<f64> = match usable_guess {
            Some(g) => g
                .iter()
                .enumerate()
                .map(|(i, &v)| if fine.constrained[i] { 0.0 } else { v as f64 })
                .collect(),
            None => vec![0.0f64; n_dofs],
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

        if is_unconverged(rel_res, rel_tol) {
            let r32: Vec<f32> = r.iter().map(|&v| v as f32).collect();
            let mut z: Vec<f64> = self
                .v_cycle(0, &r32)
                .into_iter()
                .map(|v| v as f64)
                .collect();
            let mut p = z.clone();
            let mut rz = dot64(&r, &z);
            let mut ap = vec![0.0f64; n_dofs];

            for iter in 1..=max_iters {
                check_cancelled(cancel, "structural PCG iteration")?;
                iters = iter;
                apply_fine(&p, &mut ap)?;
                let pap = dot64(&p, &ap);
                if !pap.is_finite() || !rz.is_finite() {
                    return Err(BlocksError::NonFiniteResult(format!(
                        "structural PCG broke down at iteration {iter}: p'Ap = {pap}, r'z = {rz}"
                    )));
                }
                if pap <= 1e-30 {
                    // Loss of positive-definiteness / exhausted Krylov space: stop and let the
                    // caller see the (unconverged) residual.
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
                if !rel_res.is_finite() {
                    return Err(BlocksError::NonFiniteResult(format!(
                        "structural PCG residual became {rel_res} at iteration {iter}"
                    )));
                }
                progress::report("structural_pcg", iter, Some(max_iters), Some(rel_res));
                if is_converged(rel_res, rel_tol) {
                    break;
                }
                let r32: Vec<f32> = r.iter().map(|&v| v as f32).collect();
                z = self
                    .v_cycle(0, &r32)
                    .into_iter()
                    .map(|v| v as f64)
                    .collect();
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
        let x32: Vec<f32> = x.into_iter().map(|v| v as f32).collect();
        ensure_finite_f32("structural displacement solution", &x32)?;
        ensure_finite_scalar("structural relative residual", rel_res)?;
        Ok((
            x32,
            PcgOutcome {
                iterations: iters,
                relative_residual: rel_res,
                warm_start_used,
            },
        ))
    }
}

/// Returns a description of a rigid-body mode left free by the constrained DOFs of `level`,
/// or `None` when all six (three translations, three rotations) are restrained.
///
/// Each constrained DOF (axis `a` at position `x`) restrains the rigid motion `t + w × x` along
/// `e_a`, i.e. contributes the 6-vector `g = [e_a, x × e_a]`. The modes are all restrained iff
/// `G = Σ g gᵀ` has full rank 6.
fn unrestrained_rigid_mode(level: &SolidGmgLevel) -> Option<&'static str> {
    if level.num_nodes == 0 {
        return Some("no nodes");
    }
    // Centre and scale coordinates so translations and rotations are comparable in magnitude.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for nc in &level.node_coords {
        for a in 0..3 {
            lo[a] = lo[a].min(nc[a] as f64);
            hi[a] = hi[a].max(nc[a] as f64);
        }
    }
    let centre = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let scale = (hi[0] - lo[0])
        .max(hi[1] - lo[1])
        .max(hi[2] - lo[2])
        .max(1.0);

    let mut g = [0.0f64; 36];
    let mut n_constrained = 0usize;
    for (nid, nc) in level.node_coords.iter().enumerate() {
        let x = [
            (nc[0] as f64 - centre[0]) / scale,
            (nc[1] as f64 - centre[1]) / scale,
            (nc[2] as f64 - centre[2]) / scale,
        ];
        for a in 0..3 {
            if !level.constrained[nid * 3 + a] {
                continue;
            }
            n_constrained += 1;
            let mut v = [0.0f64; 6];
            v[a] = 1.0;
            // (w × x)·e_a = w·(x × e_a)
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            v[3 + b] = x[c];
            v[3 + c] = -x[b];
            for i in 0..6 {
                for j in 0..6 {
                    g[i * 6 + j] += v[i] * v[j];
                }
            }
        }
    }
    if n_constrained == 0 {
        return Some("no constrained DOF");
    }
    let (eigs, q) = crate::modal::symmetric_jacobi_eigen(6, &g);
    let max_eig = eigs.iter().cloned().fold(0.0f64, f64::max);
    let (min_idx, min_eig) = eigs
        .iter()
        .cloned()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    if min_eig > 1e-9 * max_eig.max(1e-300) {
        return None;
    }
    // Describe the free mode by its dominant component.
    let mut dom = 0usize;
    let mut dom_val = 0.0f64;
    for i in 0..6 {
        let v = q[i * 6 + min_idx].abs();
        if v > dom_val {
            dom_val = v;
            dom = i;
        }
    }
    Some(match dom {
        0 => "translation along X",
        1 => "translation along Y",
        2 => "translation along Z",
        3 => "rotation about X",
        4 => "rotation about Y",
        _ => "rotation about Z",
    })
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
    /// Raw per-element finite-element stress (the data the nodal recovery is fitted to).
    pub element_stresses: Vec<ElementStress>,
    /// Recovered (superconvergent patch) Cauchy stress per node
    /// `[sxx, syy, szz, sxy, syz, szx]` [Pa], same node order as `node_grid_coords`.
    pub nodal_stress_pa: Vec<[f32; 6]>,
    /// Von Mises stress of the recovered nodal tensor [Pa].
    pub nodal_von_mises_pa: Vec<f32>,
    /// Peak of the recovered nodal von Mises field [Pa] over nodes that are not fully fixed.
    /// `hotspots[0].value_si` is this number.
    pub peak_von_mises_pa: f64,
    /// Zienkiewicz-Zhu distance between the recovered and the raw element stress [%]
    /// (`100 * ||sigma* - sigma_h|| / ||sigma*||`); it shrinks as the grid resolves the field.
    pub stress_recovery_error_pct: f64,
    /// Total external load assembled on the model [N] (force, pressure, traction, gravity).
    pub applied_force_n: [f64; 3],
    /// Total support reaction [N], summed from the internal forces at the constrained DOFs;
    /// it balances `applied_force_n` to the solver tolerance. `None` for the aggregated
    /// cut-cell solver, whose operator on the cut cells is not the one this sum uses.
    pub reaction_force_n: Option<[f64; 3]>,
    /// Minimum safety factor against yield (`yield / peak_von_mises`), if yield strength is known
    /// and the model is actually stressed (`None` rather than infinity for an unstressed model).
    pub min_safety_factor: Option<f64>,
    /// Top-K stress hotspots mapped back to world space and nearest `FeatureRegion` / Sprint `EntityRef`.
    pub hotspots: Vec<Hotspot>,
    pub iterations: usize,
    pub relative_residual: f64,
    /// `true` only when `relative_residual <= relative_tolerance` (NaN-safe).
    pub converged: bool,
    /// `true` only when the caller's initial guess was actually used to start the iteration.
    pub warm_start_used: bool,
    /// `true` when the coarsest multigrid level could not be solved exactly (see the
    /// `coarse_solver_fallback` flag in `confidence`).
    pub coarse_solver_fallback: bool,
    pub solve_time_ms: f64,
    pub confidence: ConfidenceReport,
}

/// Shared structural post-check and `ConfidenceReport` assembly for the GMG and AgFEM paths.
/// Every scalar is checked finite; the grade is derived from the evidence, never asserted.
pub(crate) struct StructuralEvidence<'a> {
    pub grid: &'a BrickGrid,
    pub problem: &'a StructuralProblem,
    pub active_elements: usize,
    pub max_disp: f64,
    pub peak_vm_pa: f64,
    pub iterations: usize,
    pub relative_residual: f64,
    pub tolerance: f64,
    pub coarse_fallback: Option<PhysicsFlag>,
    pub solver_label: &'a str,
}

impl StructuralEvidence<'_> {
    pub fn into_report(self) -> Result<(ConfidenceReport, bool, Option<f64>)> {
        let max_disp = ensure_finite_scalar("max displacement", self.max_disp)?;
        let peak_vm_pa = ensure_finite_scalar("peak von Mises stress", self.peak_vm_pa)?;
        ensure_finite_scalar("relative residual", self.relative_residual)?;
        let converged = is_converged(self.relative_residual, self.tolerance);

        let mut flags = Vec::new();
        if !converged {
            flags.push(PhysicsFlag::error(
                "structural_unconverged",
                format!(
                    "{} stopped at rel_res={:.2e} (tolerance {:.1e}) after {} iterations; displacements and stresses are not a solution of the model.",
                    self.solver_label, self.relative_residual, self.tolerance, self.iterations
                ),
            ));
        }
        if let Some(f) = self.coarse_fallback {
            flags.push(f);
        }
        let min_safety_factor = self
            .problem
            .yield_strength_pa
            .filter(|_| peak_vm_pa > 1.0)
            .map(|sy| sy / peak_vm_pa);
        if let Some(sy) = self.problem.yield_strength_pa {
            if peak_vm_pa > sy {
                flags.push(PhysicsFlag::error(
                    "yield_exceeded",
                    format!(
                        "Peak von Mises ({:.1} MPa) exceeds yield ({:.1} MPa); linear elasticity no longer applies (needs a plasticity / local fillet check in a full-fidelity solver).",
                        peak_vm_pa * 1e-6,
                        sy * 1e-6
                    ),
                ));
            } else if peak_vm_pa > 0.8 * sy {
                flags.push(PhysicsFlag::warning(
                    "near_yield",
                    format!(
                        "Peak von Mises ({:.1} MPa) is {:.0}% of yield ({:.1} MPa); verify the local stress concentration.",
                        peak_vm_pa * 1e-6,
                        (peak_vm_pa / sy) * 100.0,
                        sy * 1e-6
                    ),
                ));
            }
        }
        let g = self.grid;
        let char_len = (g.brick_dims[0].max(g.brick_dims[1]).max(g.brick_dims[2])
            * BRICK_DIM as u32) as f64
            * g.voxel_size as f64;
        if char_len > 0.0 && max_disp / char_len > 0.05 {
            flags.push(PhysicsFlag::warning(
                "large_deflection",
                format!(
                    "Max deflection ({:.2} mm) exceeds 5% of part length; geometric nonlinearity likely (needs a large-displacement full-fidelity solve).",
                    max_disp * 1e3
                ),
            ));
        }

        let confidence = ConfidenceReport::from_evidence(
            // No discretisation-error estimate is available from a single-grid solve; the
            // two-level estimate is attached by `crate::estimate::attach_two_level_estimate`.
            EstimatedUncertainty::not_estimated(),
            g.resolution_report(self.active_elements),
            flags,
            vec![
                "plasticity".into(),
                "geometric_nonlinearity".into(),
                "contact".into(),
            ],
        );
        Ok((confidence, converged, min_safety_factor))
    }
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
        Self::solve_cancellable(grid, problem, initial_guess, gpu, None)
    }

    /// [`Self::solve`] with cooperative cancellation, polled once per PCG iteration.
    /// A cancelled solve returns `BlocksError::Cancelled` and no partial result.
    pub fn solve_cancellable(
        grid: &BrickGrid,
        problem: &StructuralProblem,
        initial_guess: Option<&[f32]>,
        gpu: Option<&WgpuBackend>,
        cancel: Option<&AtomicBool>,
    ) -> Result<StructuralResult> {
        let t0 = Instant::now();
        problem.validate()?;
        check_cancelled(cancel, "before structural assembly")?;
        let hier = SolidHierarchy::build(grid, problem)?;
        hier.ensure_well_posed(grid, problem, true)?;
        let fine = &hier.levels[0];

        let gpu_op = gpu
            .map(|g| {
                SolidGpuOperator::new(
                    g,
                    fine.num_nodes * 3,
                    &fine.elem_ref.k_condensed_f64,
                    &fine.colored_nodes,
                    &fine.colored_scales,
                    fine.color_ranges,
                )
            })
            .transpose()?;

        let (mut u, outcome) = hier.solve_pcg(
            &hier.rhs,
            initial_guess,
            problem.relative_tolerance,
            problem.max_iterations,
            gpu_op.as_ref(),
            cancel,
        )?;

        // Restore nonzero prescribed Dirichlet displacements
        for i in 0..u.len() {
            if fine.constrained[i] {
                u[i] = hier.u_dirichlet[i];
            }
        }
        ensure_finite_f32("structural displacement field", &u)?;

        let max_disp = u
            .par_chunks_exact(3)
            .map(|c| ((c[0] as f64).powi(2) + (c[1] as f64).powi(2) + (c[2] as f64).powi(2)).sqrt())
            .reduce(|| 0.0f64, f64::max);

        // Superconvergent patch recovery of the nodal stress field, its peak and hotspots.
        let RecoveredStress {
            element_stresses,
            nodal_stress_pa,
            nodal_von_mises_pa,
            peak_von_mises_pa: peak_vm_pa,
            hotspots,
            recovery_error_pct,
        } = StressRecovery::recover(
            grid,
            fine,
            &hier.elem_region_tags,
            &u,
            problem.top_k_hotspots,
        );
        ensure_finite_stresses(&element_stresses)?;
        ensure_finite_f32("recovered nodal von Mises stress", &nodal_von_mises_pa)?;
        let reaction_force_n = hier.reaction_force_n(&u);

        let coarse_fallback = hier.coarse_fallback_flag();
        let coarse_solver_fallback = coarse_fallback.is_some();
        let (mut confidence, converged, min_safety_factor) = StructuralEvidence {
            grid,
            problem,
            active_elements: fine.colored_nodes.len(),
            max_disp,
            peak_vm_pa,
            iterations: outcome.iterations,
            relative_residual: outcome.relative_residual,
            tolerance: problem.relative_tolerance,
            coarse_fallback,
            solver_label: "PCG-GMG",
        }
        .into_report()?;
        let load_flags = hier.load_flags();
        if !load_flags.is_empty() {
            confidence.physics_flags.extend(load_flags);
            confidence.regrade();
        }

        Ok(StructuralResult {
            nodal_displacement_m: u,
            node_grid_coords: fine.node_coords.clone(),
            max_displacement_m: max_disp,
            element_stresses,
            nodal_stress_pa,
            nodal_von_mises_pa,
            peak_von_mises_pa: peak_vm_pa,
            stress_recovery_error_pct: recovery_error_pct,
            applied_force_n: hier.applied_force_n,
            reaction_force_n: Some(reaction_force_n),
            min_safety_factor,
            hotspots,
            iterations: outcome.iterations,
            relative_residual: outcome.relative_residual,
            converged,
            warm_start_used: outcome.warm_start_used,
            coarse_solver_fallback,
            solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
            confidence,
        })
    }
}

/// Every recovered element stress must be finite (`f64::max` would silently drop a NaN peak).
pub(crate) fn ensure_finite_stresses(stresses: &[ElementStress]) -> Result<()> {
    match stresses.iter().position(|e| !e.von_mises_pa.is_finite()) {
        None => Ok(()),
        Some(i) => Err(BlocksError::NonFiniteResult(format!(
            "recovered von Mises stress of element {i} is {}",
            stresses[i].von_mises_pa
        ))),
    }
}
