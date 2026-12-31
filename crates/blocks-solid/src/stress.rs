//! Stress recovery for the `C3D8I` voxel solvers.
//!
//! The finite-element stress is discontinuous between elements and most accurate at the
//! `2 x 2 x 2` Gauss points. A continuous nodal stress field is recovered from it in two steps.
//!
//! 1. **Superconvergent patch recovery** (Zienkiewicz-Zhu). At every node a linear polynomial
//!    `sigma(x) = a + B x` is fitted by least squares, one stress component at a time, to the
//!    Gauss-point stresses of the elements attached to the node and evaluated at the node.
//!    Each element samples two levels in every direction, so the fit is determined even for a
//!    corner node with a single element, and on a boundary it *extrapolates* to the surface.
//!    (The plain average of the nearest Gauss points, which this replaces, reads the stress
//!    0.21 h below the surface: 10% low on the outer fibre of a beam four voxels thick.)
//! 2. **Averaging along the surface** for nodes on the boundary of the voxel body. A curved or
//!    inclined surface is a staircase of voxel faces; the stress at its nodes alternates
//!    between nearly unloaded outer corners and over-stressed inner corners. Each boundary
//!    node therefore keeps a quarter of its own step-1 value and takes the rest from the
//!    weighted mean of the step-1 values of the boundary nodes within one cell that face the
//!    same way. On a flat, grid-aligned face this changes nothing for a
//!    stress that varies linearly along the face.
//!
//! Everything reported downstream (peak von Mises, hotspots, safety factor, the voxel field,
//! the `2h` error estimate) is taken from the recovered nodal field, so the peak and the first
//! hotspot are the same number. [`RecoveredStress::recovery_error_pct`] is the Zienkiewicz-Zhu
//! measure of how far the recovered field is from the raw element stress.
//!
//! Measured against closed-form solutions (`analytic_tests`): outer-fibre bending stress of a
//! grid-aligned cantilever is exact to round-off; the stress concentration of a plate with a
//! hole is 15% low with the hole radius 4 voxels and 7% low at 6 voxels (step 2 flattens a
//! peak only a few voxels wide); the bore-wall peak of a thick cylinder is 4% low, 5% high and
//! about 17% high with the wall 10, 20 and 40 voxels thick (the staircase error is bounded but does
//! not vanish with refinement).
//!
//! Limits that recovery cannot remove: the body the solver sees is the set of voxels whose
//! centre is inside the geometry, so a surface is located to within half a voxel and a wall
//! thinner than half a voxel is absent (reported by the `thin_wall_underresolved` flag); a
//! staircased surface leaves an error of order 10-15% in the surface peak at any resolution;
//! and a point support or a re-entrant sharp corner is a true singularity whose value grows
//! with refinement.

use std::collections::HashMap;

use blocks_core::Hotspot;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, unpack_region_id};
use rayon::prelude::*;

use crate::element::NODE_COORDS;
use crate::gmg::SolidGmgLevel;

/// `Hotspot::quantity` of a stress hotspot (unit in `blocks_core::hotspot_quantity_unit`).
pub const HOTSPOT_QUANTITY_VON_MISES: &str = "von_mises_pa";

/// Squared radius, in voxels, of the kernel `1 - d^2 / r^2` that averages boundary nodes along
/// the surface: the node itself (weight 1), its face neighbours (0.56) and edge neighbours (0.11).
pub const SURFACE_KERNEL_RADIUS_SQ: f64 = 2.25;
/// Share of a boundary node's own patch value kept on top of the kernel mean. A wider filter
/// removes more of the staircase error but flattens a real peak a few voxels wide; this value
/// keeps both within the measured figures quoted in the module documentation.
pub const SURFACE_OWN_SHARE: f64 = 0.25;

#[derive(Clone, Copy, Debug)]
pub struct ElementStress {
    pub voxel_idx: usize,
    pub vol_frac: f32,
    pub center_m: [f32; 3],
    /// Raw finite-element Cauchy stress at the element centre `[sxx, syy, szz, sxy, syz, szx]` [Pa].
    pub cauchy_pa: [f32; 6],
    /// Raw finite-element von Mises stress at the element centre [Pa].
    pub von_mises_pa: f32,
    /// Largest raw von Mises stress at the element's eight Gauss points [Pa].
    pub max_gauss_von_mises_pa: f32,
}

#[inline]
pub fn von_mises(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, sxy, syz, szx] = s;
    let d1 = sxx - syy;
    let d2 = syy - szz;
    let d3 = szz - sxx;
    (0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * (sxy * sxy + syz * syz + szx * szx)).sqrt()
}

/// Output of [`StressRecovery::recover`].
#[derive(Clone, Debug)]
pub struct RecoveredStress {
    /// Raw per-element stresses (the data the recovery was fitted to).
    pub element_stresses: Vec<ElementStress>,
    /// Recovered Cauchy stress per node `[sxx, syy, szz, sxy, syz, szx]` [Pa].
    pub nodal_stress_pa: Vec<[f32; 6]>,
    /// Von Mises stress of the recovered nodal tensor [Pa].
    pub nodal_von_mises_pa: Vec<f32>,
    /// Largest recovered nodal von Mises stress over nodes that are not fully fixed [Pa].
    /// (A fully fixed node is a support point, where the model's stress is singular.)
    pub peak_von_mises_pa: f64,
    /// Spatially separated maxima of the recovered nodal field; `hotspots[0].value_si` is
    /// `peak_von_mises_pa`.
    pub hotspots: Vec<Hotspot>,
    /// Zienkiewicz-Zhu relative distance between the recovered and the raw element stress,
    /// `100 * ||sigma* - sigma_h|| / ||sigma*||` over all elements [%].
    pub recovery_error_pct: f64,
}

/// Linear description of one element's stress: centre value and the slope per natural
/// coordinate, for each of the six components. The `2 x 2 x 2` Gauss-point values enter a
/// linear least-squares fit only through these (the bilinear parts of the element stress sum
/// to zero against `1, xi, eta, zeta` over the Gauss points).
#[derive(Clone, Copy)]
struct ElementLinear {
    a0: [f32; 6],
    slope: [[f32; 6]; 3],
}

/// Normal equations of the linear fit of one node, in units of the voxel size.
#[derive(Clone, Copy, Default)]
struct PatchFit {
    /// Symmetric 4 x 4 matrix `sum w [1, c; c, c c^T + I/12]`.
    a: [[f64; 4]; 4],
    /// Right-hand sides, one column per stress component.
    b: [[f64; 6]; 4],
}

impl PatchFit {
    /// Add the eight Gauss points of an element whose centre is at `c` (voxel units, relative
    /// to the node) with weight `w`.
    fn add(&mut self, c: [f64; 3], lin: &ElementLinear, w: f64) {
        // Gauss points sit at c +- 0.5/sqrt(3) per axis: mean offset c, variance 1/12 per axis.
        const VAR: f64 = 1.0 / 12.0;
        let p = [1.0, c[0], c[1], c[2]];
        for i in 0..4 {
            for j in 0..4 {
                self.a[i][j] += w * p[i] * p[j];
            }
        }
        for ax in 0..3 {
            self.a[ax + 1][ax + 1] += w * VAR;
        }
        for comp in 0..6 {
            let a0 = lin.a0[comp] as f64;
            self.b[0][comp] += w * a0;
            for ax in 0..3 {
                // d sigma / d x = 2 * slope per natural coordinate (x = c + xi / 2).
                self.b[ax + 1][comp] += w * (c[ax] * a0 + VAR * 2.0 * lin.slope[ax][comp] as f64);
            }
        }
    }

    /// Value of the fitted polynomial at the node, or `None` when the fit is singular.
    fn solve_at_node(&self) -> Option<[f64; 6]> {
        // Cholesky of the 4 x 4 SPD matrix.
        let mut l = [[0.0f64; 4]; 4];
        for i in 0..4 {
            for j in 0..=i {
                let mut s = self.a[i][j];
                for k in 0..j {
                    s -= l[i][k] * l[j][k];
                }
                if i == j {
                    if s.is_nan() || s <= 1e-12 * self.a[0][0].max(1e-300) {
                        return None;
                    }
                    l[i][j] = s.sqrt();
                } else {
                    l[i][j] = s / l[j][j];
                }
            }
        }
        let mut out = [0.0f64; 6];
        for comp in 0..6 {
            let mut y = [0.0f64; 4];
            for i in 0..4 {
                let mut s = self.b[i][comp];
                for k in 0..i {
                    s -= l[i][k] * y[k];
                }
                y[i] = s / l[i][i];
            }
            let mut x = [0.0f64; 4];
            for i in (0..4).rev() {
                let mut s = y[i];
                for k in (i + 1)..4 {
                    s -= l[k][i] * x[k];
                }
                x[i] = s / l[i][i];
            }
            out[comp] = x[0];
        }
        out.iter().all(|v| v.is_finite()).then_some(out)
    }
}

/// Centre of the element in which a node has local index `local`, relative to the node, in
/// voxel units: half a voxel away from the node's corner of the element.
#[inline]
fn patch_offset(local: usize) -> [f64; 3] {
    let nc = NODE_COORDS[local];
    [-0.5 * nc[0], -0.5 * nc[1], -0.5 * nc[2]]
}

pub struct StressRecovery;

impl StressRecovery {
    /// Recover the nodal stress field of displacement `u` on `fine` by superconvergent patch
    /// recovery and extract the peak and the top-`top_k` hotspots from it.
    pub(crate) fn recover(
        grid: &BrickGrid,
        fine: &SolidGmgLevel,
        elem_region_tags: &[u16],
        u: &[f32],
        top_k: usize,
    ) -> RecoveredStress {
        let h = grid.voxel_size;
        let origin = grid.origin;
        let gp = 1.0 / 3.0f64.sqrt();
        let n_elems = fine.colored_nodes.len();
        let n_nodes = fine.num_nodes;

        // 1. Per-element raw stress: centre, Gauss-point maximum and linear description.
        let per_elem: Vec<(ElementStress, ElementLinear)> = (0..n_elems)
            .into_par_iter()
            .map(|e| {
                let nodes = fine.colored_nodes[e];
                let mut ue = [0.0f64; 24];
                for i in 0..8 {
                    let d = nodes[i] as usize * 3;
                    ue[i * 3] = u[d] as f64;
                    ue[i * 3 + 1] = u[d + 1] as f64;
                    ue[i * 3 + 2] = u[d + 2] as f64;
                }
                let sig_c = fine.elem_ref.stress_at(&ue, 0.0, 0.0, 0.0);
                let vm_c = von_mises(sig_c);

                let mut max_gp_vm = vm_c;
                let mut mean = [0.0f64; 6];
                let mut slope = [[0.0f64; 6]; 3];
                for corner in NODE_COORDS {
                    let s_gp = fine.elem_ref.stress_at(
                        &ue,
                        gp * corner[0],
                        gp * corner[1],
                        gp * corner[2],
                    );
                    max_gp_vm = max_gp_vm.max(von_mises(s_gp));
                    for comp in 0..6 {
                        mean[comp] += 0.125 * s_gp[comp];
                        for ax in 0..3 {
                            // slope = sum(xi_g * s_g) / sum(xi_g^2), xi_g = corner / sqrt(3).
                            slope[ax][comp] += (3.0 / 8.0) * gp * corner[ax] * s_gp[comp];
                        }
                    }
                }

                let ec = fine.colored_elem_coords[e];
                let center_m = [
                    origin[0] + (ec[0] as f32 + 0.5) * h,
                    origin[1] + (ec[1] as f32 + 0.5) * h,
                    origin[2] + (ec[2] as f32 + 0.5) * h,
                ];
                let to32 = |v: [f64; 6]| v.map(|x| x as f32);
                (
                    ElementStress {
                        voxel_idx: fine.colored_voxel_idx[e],
                        vol_frac: grid.vol_frac[fine.colored_voxel_idx[e]],
                        center_m,
                        cauchy_pa: to32(sig_c),
                        von_mises_pa: vm_c as f32,
                        max_gauss_von_mises_pa: max_gp_vm as f32,
                    },
                    ElementLinear {
                        a0: to32(mean),
                        slope: [to32(slope[0]), to32(slope[1]), to32(slope[2])],
                    },
                )
            })
            .collect();
        let (stresses, linear): (Vec<ElementStress>, Vec<ElementLinear>) =
            per_elem.into_iter().unzip();

        // 2. Node -> attached elements (slot = the node's local index in that element).
        const NONE: u32 = u32::MAX;
        let mut node_elems = vec![[NONE; 8]; n_nodes];
        for (e, nodes) in fine.colored_nodes.iter().enumerate() {
            for (local, &nid) in nodes.iter().enumerate() {
                node_elems[nid as usize][local] = e as u32;
            }
        }
        // 3. Patch fit per node: the node's own patch of attached elements.
        let patch_stress: Vec<[f32; 6]> = (0..n_nodes)
            .into_par_iter()
            .map(|nid| {
                let attached = node_elems[nid];
                let mut fit = PatchFit::default();
                for (local, &e) in attached.iter().enumerate() {
                    if e != NONE {
                        fit.add(patch_offset(local), &linear[e as usize], 1.0);
                    }
                }
                match fit.solve_at_node() {
                    Some(s) => s.map(|v| v as f32),
                    // Cannot happen for a node with an element (two sample levels per axis),
                    // but never divide by a singular fit: fall back to the patch mean.
                    None => {
                        let count = attached.iter().filter(|&&e| e != NONE).count().max(1);
                        let mut s = [0.0f64; 6];
                        for &e in attached.iter().filter(|&&e| e != NONE) {
                            for comp in 0..6 {
                                s[comp] += linear[e as usize].a0[comp] as f64 / count as f64;
                            }
                        }
                        s.map(|v| v as f32)
                    }
                }
            })
            .collect();

        // 3b. Boundary nodes: average along the surface over one cell (see module docs).
        // `outward[n]` points from the node's attached elements out of the body; it is zero
        // for an interior node.
        let outward: Vec<[f32; 3]> = node_elems
            .par_iter()
            .map(|attached| {
                let mut g = [0.0f32; 3];
                for (local, &e) in attached.iter().enumerate() {
                    if e != NONE {
                        let c = patch_offset(local);
                        for a in 0..3 {
                            g[a] -= c[a] as f32;
                        }
                    }
                }
                g
            })
            .collect();
        let is_boundary = |n: usize| node_elems[n].contains(&NONE);
        let node_at: HashMap<[u32; 3], u32> = fine
            .node_coords
            .iter()
            .enumerate()
            .filter(|&(n, _)| is_boundary(n))
            .map(|(n, &c)| (c, n as u32))
            .collect();
        let nodal_stress: Vec<[f32; 6]> = (0..n_nodes)
            .into_par_iter()
            .map(|nid| {
                if !is_boundary(nid) {
                    return patch_stress[nid];
                }
                let nc = fine.node_coords[nid];
                let g = outward[nid];
                let mut acc = [0.0f64; 6];
                let mut wsum = 0.0f64;
                for dz in -1i64..=1 {
                    for dy in -1i64..=1 {
                        for dx in -1i64..=1 {
                            let d2 = (dx * dx + dy * dy + dz * dz) as f64;
                            let w = 1.0 - d2 / SURFACE_KERNEL_RADIUS_SQ;
                            let (x, y, z) =
                                (nc[0] as i64 + dx, nc[1] as i64 + dy, nc[2] as i64 + dz);
                            if w <= 0.0 || x < 0 || y < 0 || z < 0 {
                                continue;
                            }
                            let Some(&j) = node_at.get(&[x as u32, y as u32, z as u32]) else {
                                continue;
                            };
                            let j = j as usize;
                            // Only nodes on a surface facing the same way: the two faces of a
                            // one-voxel wall, or of a sharp edge, are not averaged together.
                            let gj = outward[j];
                            let facing = g[0] * gj[0] + g[1] * gj[1] + g[2] * gj[2];
                            if j != nid && facing <= 0.0 {
                                continue;
                            }
                            for comp in 0..6 {
                                acc[comp] += w * patch_stress[j][comp] as f64;
                            }
                            wsum += w;
                        }
                    }
                }
                let own = patch_stress[nid];
                let mut out = [0.0f32; 6];
                for comp in 0..6 {
                    out[comp] = (SURFACE_OWN_SHARE * own[comp] as f64
                        + (1.0 - SURFACE_OWN_SHARE) * acc[comp] / wsum)
                        as f32;
                }
                out
            })
            .collect();
        drop(patch_stress);
        let nodal_vm: Vec<f32> = nodal_stress
            .par_iter()
            .map(|s| von_mises(s.map(|v| v as f64)) as f32)
            .collect();

        // 4. Zienkiewicz-Zhu distance between recovered and raw stress, at element centres.
        let (num, den) = (0..n_elems)
            .into_par_iter()
            .map(|e| {
                let mut star = [0.0f64; 6];
                for &nid in &fine.colored_nodes[e] {
                    for comp in 0..6 {
                        star[comp] += 0.125 * nodal_stress[nid as usize][comp] as f64;
                    }
                }
                let (mut n, mut d) = (0.0f64, 0.0f64);
                for comp in 0..6 {
                    // Shear components count twice in the tensor norm.
                    let wgt = if comp < 3 { 1.0 } else { 2.0 };
                    let diff = star[comp] - linear[e].a0[comp] as f64;
                    n += wgt * diff * diff;
                    d += wgt * star[comp] * star[comp];
                }
                (n, d)
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        let recovery_error_pct = if den > 0.0 {
            100.0 * (num / den).sqrt()
        } else {
            0.0
        };

        // 5. Peak and hotspots from the recovered nodal field. Fully fixed nodes are support
        //    points and are left out.
        let fully_fixed = |n: usize| {
            fine.constrained[n * 3] && fine.constrained[n * 3 + 1] && fine.constrained[n * 3 + 2]
        };
        let mut candidates: Vec<(usize, f32)> = (0..n_nodes)
            .filter(|&n| !fully_fixed(n))
            .map(|n| (n, nodal_vm[n]))
            .collect();
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let peak_vm = candidates.first().map_or(0.0, |c| c.1 as f64);

        let node_pos = |n: usize| {
            let c = fine.node_coords[n];
            [
                origin[0] + c[0] as f32 * h,
                origin[1] + c[1] as f32 * h,
                origin[2] + c[2] as f32 * h,
            ]
        };
        let min_sep_sq = (4.0 * h) * (4.0 * h);
        let mut hotspots: Vec<Hotspot> = Vec::with_capacity(top_k);
        for &(n, vm) in &candidates {
            if hotspots.len() >= top_k {
                break;
            }
            let pos = node_pos(n);
            let too_close = hotspots.iter().any(|hs| {
                let dx = hs.position_m[0] - pos[0];
                let dy = hs.position_m[1] - pos[1];
                let dz = hs.position_m[2] - pos[2];
                dx * dx + dy * dy + dz * dz < min_sep_sq
            });
            if too_close {
                continue;
            }
            // Region of the surface the node sits on: the tag of an attached element.
            let mut rid = 0u16;
            for &e in node_elems[n].iter().filter(|&&e| e != NONE) {
                let e = e as usize;
                let tag = if elem_region_tags[e] != 0 {
                    elem_region_tags[e]
                } else {
                    unpack_region_id(grid.flags_region[stresses[e].voxel_idx])
                };
                if tag != 0 {
                    rid = tag;
                    break;
                }
            }
            let region = grid.regions.iter().find(|r| r.id == rid);
            hotspots.push(Hotspot {
                rank: hotspots.len() + 1,
                quantity: HOTSPOT_QUANTITY_VON_MISES.into(),
                value_si: vm as f64,
                position_m: pos,
                suggested_refine_radius_m: 3.0 * h,
                region_id: rid,
                region_name: region.map(|r| r.name.clone()),
                entity_ref: region.and_then(|r| r.entity_ref.clone()),
            });
        }

        RecoveredStress {
            element_stresses: stresses,
            nodal_stress_pa: nodal_stress,
            nodal_von_mises_pa: nodal_vm,
            peak_von_mises_pa: peak_vm,
            hotspots,
            recovery_error_pct,
        }
    }
}

/// Maps nodal fields of a structural result onto the voxel slots of its grid, for field
/// extraction, probing and export.
///
/// A voxel whose eight corner nodes all belong to the solved body takes the mean of its nodes.
/// A voxel that contains the surface but is not an element of the body (a cut cell whose centre
/// is outside) takes the mean of those of its corner nodes that are solved, so a renderer that
/// samples the voxel under the true surface finds a value there. Voxels with no solved corner
/// hold `None`.
pub struct NodalVoxelMap {
    /// Per voxel slot: the solved corner nodes (`u32::MAX` = not solved) and how many there are.
    corners: Vec<([u32; 8], u8)>,
    /// Per voxel slot: bit `n` set when corner `n` lies on a face of the voxel body's boundary.
    surface_mask: Vec<u8>,
}

impl NodalVoxelMap {
    /// Build the map for nodes at integer grid coordinates `node_grid_coords` on `grid`.
    pub fn build(grid: &BrickGrid, node_grid_coords: &[[u32; 3]]) -> Self {
        const NONE: u32 = u32::MAX;
        let node_at: HashMap<[u32; 3], u32> = node_grid_coords
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u32))
            .collect();
        let slots = grid.total_voxel_slots();
        let corners: Vec<([u32; 8], u8)> = (0..slots)
            .into_par_iter()
            .map(|slot| {
                let vf = grid.vol_frac[slot];
                if vf.is_nan() || vf <= 0.0 {
                    return ([NONE; 8], 0);
                }
                let [bx, by, bz] = grid.brick_coords[slot / BRICK_VOL];
                let li = slot % BRICK_VOL;
                let g = [
                    bx * BRICK_DIM as u32 + (li % BRICK_DIM) as u32,
                    by * BRICK_DIM as u32 + ((li / BRICK_DIM) % BRICK_DIM) as u32,
                    bz * BRICK_DIM as u32 + (li / (BRICK_DIM * BRICK_DIM)) as u32,
                ];
                let mut ids = [NONE; 8];
                let mut count = 0u8;
                for (n, id) in ids.iter_mut().enumerate() {
                    let key = [
                        g[0] + (n & 1) as u32,
                        g[1] + ((n >> 1) & 1) as u32,
                        g[2] + ((n >> 2) & 1) as u32,
                    ];
                    if let Some(&i) = node_at.get(&key) {
                        *id = i;
                        count += 1;
                    }
                }
                (ids, count)
            })
            .collect();

        // A voxel with all eight corners solved is part of the body; one of its faces is on
        // the body's boundary when the voxel beyond it is not.
        let full = |slot: usize| corners[slot].1 == 8;
        let surface_mask: Vec<u8> = (0..slots)
            .into_par_iter()
            .map(|slot| {
                if !full(slot) {
                    return 0;
                }
                let bid = slot / BRICK_VOL;
                let li = slot % BRICK_VOL;
                let l = [
                    (li % BRICK_DIM) as i32,
                    ((li / BRICK_DIM) % BRICK_DIM) as i32,
                    (li / (BRICK_DIM * BRICK_DIM)) as i32,
                ];
                let mut mask = 0u8;
                for axis in 0..3 {
                    for sign in [-1i32, 1] {
                        let mut q = l;
                        q[axis] += sign;
                        let mut d = [1usize; 3];
                        for a in 0..3 {
                            if q[a] < 0 {
                                d[a] = 0;
                                q[a] += BRICK_DIM as i32;
                            } else if q[a] >= BRICK_DIM as i32 {
                                d[a] = 2;
                                q[a] -= BRICK_DIM as i32;
                            }
                        }
                        let nb = grid.brick_adj[bid][d[2] * 9 + d[1] * 3 + d[0]];
                        let beyond_full = nb != blocks_grid::EMPTY_BRICK
                            && full(
                                nb as usize * BRICK_VOL
                                    + q[0] as usize
                                    + BRICK_DIM * (q[1] as usize + BRICK_DIM * q[2] as usize),
                            );
                        if !beyond_full {
                            for n in 0..8usize {
                                let on_face = ((n >> axis) & 1 == 1) == (sign > 0);
                                if on_face {
                                    mask |= 1 << n;
                                }
                            }
                        }
                    }
                }
                mask
            })
            .collect();
        Self {
            corners,
            surface_mask,
        }
    }

    /// Heap bytes held by the map (cache accounting).
    pub fn heap_bytes(&self) -> usize {
        self.corners.capacity() * std::mem::size_of::<([u32; 8], u8)>()
            + self.surface_mask.capacity()
    }

    /// `true` when the voxel has a value (at least one solved corner node).
    pub fn has_value(&self, slot: usize) -> bool {
        self.corners.get(slot).is_some_and(|c| c.1 > 0)
    }

    /// Mean of a nodal vector field (`3` values per node) over each voxel's solved corners.
    pub fn vector(&self, nodal: &[f32]) -> Vec<Option<[f32; 3]>> {
        self.corners
            .par_iter()
            .map(|&(ids, count)| {
                if count == 0 {
                    return None;
                }
                let mut acc = [0.0f64; 3];
                for &id in ids.iter().filter(|&&id| id != u32::MAX) {
                    for a in 0..3 {
                        acc[a] += nodal[id as usize * 3 + a] as f64;
                    }
                }
                Some(acc.map(|v| (v / count as f64) as f32))
            })
            .collect()
    }

    /// A nodal scalar on the voxels. With `surface_value`, a voxel on the boundary of the
    /// body takes the mean of its nodes that lie on the boundary (the surface value, which is
    /// what a plot of the part's skin should show) instead of the mean of all eight.
    pub fn scalar(&self, nodal: &[f32], surface_value: bool) -> Vec<Option<f32>> {
        self.corners
            .par_iter()
            .zip(self.surface_mask.par_iter())
            .map(|(&(ids, count), &mask)| {
                if count == 0 {
                    return None;
                }
                let use_mask = surface_value && mask != 0;
                let (mut acc, mut n) = (0.0f64, 0usize);
                for (corner, &id) in ids.iter().enumerate() {
                    if id == u32::MAX || (use_mask && mask & (1 << corner) == 0) {
                        continue;
                    }
                    acc += nodal[id as usize] as f64;
                    n += 1;
                }
                (n > 0).then_some((acc / n as f64) as f32)
            })
            .collect()
    }
}
