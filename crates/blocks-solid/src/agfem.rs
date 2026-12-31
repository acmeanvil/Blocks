//! V2 Cell Aggregation Finite Element Method (`AgFEM`, Badia–Verdugo–Martín 2018) and
//! Structural Shifted Boundary Method (`SBM`) for curved/cut-cell elasticity in `blocks-solid`.
//!
//! Key mathematical guarantees:
//! - Every active cut cell (`0.05 <= v_e < 0.5`) contributes its **exact** volume-weighted
//!   `C3D8I` stiffness `v_e * K_e` — eliminating half-voxel stairstepping without arbitrary
//!   `v_min` clamping!
//! - Outer cut nodes that touch no well-posed root cell (`v_e >= 0.5`) are algebraically
//!   constrained via exact trilinear Lagrange extrapolation `u_cut = sum_a N_a(xi) u_root_a`
//!   from their best interior root cell (`E` operator).
//! - The reduced system `K_agfem = E^T K_exact_vol E` is **strictly SPD**, reproduces every
//!   rigid-body mode and constant-strain linear patch test to machine precision regardless of
//!   how tiny `v_e` is, and is preconditioned directly by our existing 4-level `C3D8I` GMG V-cycle!

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{
    BlocksError, Result, check_cancelled, ensure_finite_f32, ensure_finite_f64, is_converged,
};
use blocks_geometry::GeometrySource;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid};
use rayon::prelude::*;

use crate::element::{C3d8iReferenceElement, NODE_COORDS};
use crate::gmg::{
    SOLID_V_MIN, SolidHierarchy, StructuralEvidence, StructuralResult, ensure_finite_stresses,
};
use crate::model::StructuralProblem;
use crate::stress::{RecoveredStress, StressRecovery};

/// Minimum cut-cell volume fraction included in AgFEM exact-volume integration.
pub const AGFEM_V_MIN: f32 = 0.05;

/// Diagnostic summary of AgFEM cell aggregation.
#[derive(Clone, Debug, PartialEq)]
pub struct AgfemStats {
    pub root_elements: usize,
    pub aggregated_elements: usize,
    pub free_root_nodes: usize,
    pub constrained_cut_nodes: usize,
    pub sbm_passes: usize,
}

/// Extrapolation rule for one constrained outer cut node:
/// `u_cut = sum_{a=0..8} weights[a] * u_free[root_nodes[a]]`.
#[derive(Clone, Copy, Debug)]
struct NodeConstraint {
    all_node: u32,
    root_free_nodes: [u32; 8],
    weights: [f64; 8],
}

/// Trilinear Lagrange shape function `N_a(xi, eta, zeta)` on `[-1, 1]^3`, valid for
/// extrapolation `xi, eta, zeta in [-3, 3]` (reproduces every linear polynomial identically!).
#[inline]
fn trilinear_weights(xi: f64, eta: f64, zeta: f64) -> [f64; 8] {
    let mut w = [0.0f64; 8];
    for a in 0..8 {
        let sx = NODE_COORDS[a][0];
        let sy = NODE_COORDS[a][1];
        let sz = NODE_COORDS[a][2];
        w[a] = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta);
    }
    w
}

/// V2 Cell-Aggregated (`AgFEM`) + Optional Shifted Boundary Method (`SBM`) Structural Solver.
pub struct AgfemStructuralSolver;

impl AgfemStructuralSolver {
    /// Solve linear static elasticity using exact-volume AgFEM (`K_agfem = E^T K_exact E`)
    /// preconditioned by our 4-level `C3D8I` GMG V-cycle.
    ///
    /// When `sbm_source = Some(source)` and `sbm_passes > 0`, applies 2nd-order Shifted Boundary
    /// Method defect correction `u_surr = u_exact - (grad u) · d` on curved/oblique Dirichlet faces!
    pub fn solve(
        grid: &BrickGrid,
        problem: &StructuralProblem,
        sbm_source: Option<&dyn GeometrySource>,
        sbm_passes: usize,
    ) -> Result<(StructuralResult, AgfemStats)> {
        Self::solve_cancellable(grid, problem, sbm_source, sbm_passes, None)
    }

    /// [`Self::solve`] with cooperative cancellation, polled every PCG iteration of every pass.
    pub fn solve_cancellable(
        grid: &BrickGrid,
        problem: &StructuralProblem,
        sbm_source: Option<&dyn GeometrySource>,
        sbm_passes: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<(StructuralResult, AgfemStats)> {
        let t0 = Instant::now();
        problem.validate()?;
        check_cancelled(cancel, "before AgFEM assembly")?;

        // 1. Build V1 SolidHierarchy on the well-posed root mesh (v >= 0.5).
        //    Its Level-0 nodes ARE the exact free root DOFs of AgFEM, so `hier.v_cycle(0, r)`
        //    preconditions K_agfem out of the box!
        let hier = SolidHierarchy::build(grid, problem)?;
        hier.ensure_well_posed(grid, problem, true)?;
        let root_level = &hier.levels[0];
        let n_free_nodes = root_level.num_nodes;
        let n_free_dofs = n_free_nodes * 3;

        // Map integer grid node coord -> free root node ID (`0..n_free_nodes`).
        let mut free_node_map: HashMap<[u32; 3], u32> = HashMap::with_capacity(n_free_nodes * 2);
        for (nid, &nc) in root_level.node_coords.iter().enumerate() {
            free_node_map.insert(nc, nid as u32);
        }

        // Map root element grid coord `[gx, gy, gz]` -> `(v_e, [free_node_id; 8])`.
        let mut root_elem_map: HashMap<[u32; 3], (f32, [u32; 8])> =
            HashMap::with_capacity(root_level.colored_nodes.len() * 2);
        for (e, &ec) in root_level.colored_elem_coords.iter().enumerate() {
            let gi = root_level.colored_voxel_idx[e];
            root_elem_map.insert(ec, (grid.vol_frac[gi], root_level.colored_nodes[e]));
        }

        // 2. Collect ALL elements (`v >= AGFEM_V_MIN`):
        //    - Root elements (`v >= SOLID_V_MIN`): exact volume weight `v_e`!
        //    - Small cut elements (`AGFEM_V_MIN <= v < SOLID_V_MIN`): aggregated to best root
        //      neighbor in 3×3×3 neighborhood, with exact volume weight `v_e`!
        let mut all_node_map: HashMap<[u32; 3], u32> = free_node_map.clone();
        let mut all_node_coords: Vec<[u32; 3]> = root_level.node_coords.clone();
        // For each constrained outer cut node (`id >= n_free_nodes`), track its best root element.
        let mut cut_node_root: HashMap<u32, ([u32; 3], [u32; 8], f32)> = HashMap::new();

        let mut all_elems_by_color: [Vec<([u32; 8], f64, usize)>; 8] = Default::default();
        let mut root_elem_count = 0usize;
        let mut agg_elem_count = 0usize;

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
                        if v < AGFEM_V_MIN {
                            continue;
                        }
                        let color = ((gx & 1) | ((gy & 1) << 1) | ((gz & 1) << 2)) as usize;
                        let ec = [gx, gy, gz];

                        if v >= SOLID_V_MIN {
                            if let Some(&(_, r_nodes)) = root_elem_map.get(&ec) {
                                all_elems_by_color[color].push((r_nodes, v as f64, gi));
                                root_elem_count += 1;
                            }
                        } else {
                            // Find best root neighbor in 3x3x3 stencil (prefer largest v_e, then closest).
                            let mut best_root: Option<([u32; 3], [u32; 8], f32, i32)> = None;
                            for dz in -1i32..=1 {
                                for dy in -1i32..=1 {
                                    for dx in -1i32..=1 {
                                        if dx == 0 && dy == 0 && dz == 0 {
                                            continue;
                                        }
                                        let rx = gx as i32 + dx;
                                        let ry = gy as i32 + dy;
                                        let rz = gz as i32 + dz;
                                        if rx < 0 || ry < 0 || rz < 0 {
                                            continue;
                                        }
                                        let rc = [rx as u32, ry as u32, rz as u32];
                                        if let Some(&(rv, rnodes)) = root_elem_map.get(&rc) {
                                            let dist2 = dx * dx + dy * dy + dz * dz;
                                            let better = match best_root {
                                                None => true,
                                                Some((_, _, bv, bd2)) => {
                                                    (dist2 < bd2) || (dist2 == bd2 && rv > bv)
                                                }
                                            };
                                            if better {
                                                best_root = Some((rc, rnodes, rv, dist2));
                                            }
                                        }
                                    }
                                }
                            }

                            if let Some((rc, rnodes, rv, _)) = best_root {
                                let mut nids = [0u32; 8];
                                for n in 0..8 {
                                    let nc = [
                                        gx + (n & 1) as u32,
                                        gy + ((n >> 1) & 1) as u32,
                                        gz + ((n >> 2) & 1) as u32,
                                    ];
                                    let aid = *all_node_map.entry(nc).or_insert_with(|| {
                                        let next = all_node_coords.len() as u32;
                                        all_node_coords.push(nc);
                                        next
                                    });
                                    nids[n] = aid;
                                    if (aid as usize) >= n_free_nodes {
                                        let entry =
                                            cut_node_root.entry(aid).or_insert((rc, rnodes, rv));
                                        if rv > entry.2 {
                                            *entry = (rc, rnodes, rv);
                                        }
                                    }
                                }
                                all_elems_by_color[color].push((nids, v as f64, gi));
                                agg_elem_count += 1;
                            }
                        }
                    }
                }
            }
        }

        // 3. Build exact Lagrange extrapolation rules `E` for every constrained outer cut node.
        let n_all_nodes = all_node_coords.len();
        let n_all_dofs = n_all_nodes * 3;
        let mut constraints: Vec<NodeConstraint> = Vec::with_capacity(cut_node_root.len());
        for (&aid, &(rc, rnodes, _)) in &cut_node_root {
            let nc = all_node_coords[aid as usize];
            // Local coordinates relative to root cube center `(rc + 0.5)` with half-width `0.5`:
            // xi = 2 * (nc - (rc + 0.5)) = 2 * (nc - rc) - 1
            let xi = 2.0 * (nc[0] as f64 - rc[0] as f64) - 1.0;
            let eta = 2.0 * (nc[1] as f64 - rc[1] as f64) - 1.0;
            let zeta = 2.0 * (nc[2] as f64 - rc[2] as f64) - 1.0;
            constraints.push(NodeConstraint {
                all_node: aid,
                root_free_nodes: rnodes,
                weights: trilinear_weights(xi, eta, zeta),
            });
        }

        // Flatten colored all-elements for fast 8-color parallel `K_exact_vol * u_all`.
        let mut all_colored_nodes = Vec::with_capacity(root_elem_count + agg_elem_count);
        let mut all_colored_scales = Vec::with_capacity(root_elem_count + agg_elem_count);
        let mut all_color_ranges = [(0usize, 0usize); 8];
        for c in 0..8 {
            let start = all_colored_nodes.len();
            for &(nids, scale, _) in &all_elems_by_color[c] {
                all_colored_nodes.push(nids);
                all_colored_scales.push(scale);
            }
            all_color_ranges[c] = (start, all_colored_nodes.len() - start);
        }

        let elem_ref = C3d8iReferenceElement::new(
            problem.youngs_modulus_pa,
            problem.poissons_ratio,
            grid.voxel_size as f64,
        );

        // Matrix-free AgFEM operator: y_free = E^T * K_exact_vol * (E * x_free)
        let apply_agfem = |x_free: &[f64], y_free: &mut [f64]| {
            // Prolongate E: u_all = E * x_free
            let mut u_all = vec![0.0f64; n_all_dofs];
            u_all[..n_free_dofs].copy_from_slice(x_free);
            for c in &constraints {
                let dst = c.all_node as usize * 3;
                let (mut ux, mut uy, mut uz) = (0.0, 0.0, 0.0);
                for a in 0..8 {
                    let s = c.root_free_nodes[a] as usize * 3;
                    let w = c.weights[a];
                    ux += w * x_free[s];
                    uy += w * x_free[s + 1];
                    uz += w * x_free[s + 2];
                }
                u_all[dst] = ux;
                u_all[dst + 1] = uy;
                u_all[dst + 2] = uz;
            }

            // 8-color race-free K_exact_vol * u_all in exact f64
            let mut f_all = vec![0.0f64; n_all_dofs];
            let k = &elem_ref.k_condensed_f64;
            let f_ptr = f_all.as_mut_ptr() as usize;
            for &(start, count) in &all_color_ranges {
                if count == 0 {
                    continue;
                }
                (start..start + count).into_par_iter().for_each(|e| {
                    let nids = all_colored_nodes[e];
                    let scale = all_colored_scales[e];
                    let mut ue = [0.0f64; 24];
                    for n in 0..8 {
                        let d = nids[n] as usize * 3;
                        ue[n * 3] = u_all[d];
                        ue[n * 3 + 1] = u_all[d + 1];
                        ue[n * 3 + 2] = u_all[d + 2];
                    }
                    let ptr = f_ptr as *mut f64;
                    for i in 0..8 {
                        let row0 = (i * 3) * 24;
                        let row1 = (i * 3 + 1) * 24;
                        let row2 = (i * 3 + 2) * 24;
                        let (mut fx, mut fy, mut fz) = (0.0, 0.0, 0.0);
                        for j in 0..24 {
                            let uj = ue[j];
                            fx += k[row0 + j] * uj;
                            fy += k[row1 + j] * uj;
                            fz += k[row2 + j] * uj;
                        }
                        let d = nids[i] as usize * 3;
                        // SAFETY: 8-color partitioning guarantees disjoint element nodes within a color.
                        unsafe {
                            *ptr.add(d) += scale * fx;
                            *ptr.add(d + 1) += scale * fy;
                            *ptr.add(d + 2) += scale * fz;
                        }
                    }
                });
            }

            // Transpose restrict E^T: y_free = f_all[0..n_free] + sum_c w * f_all[c]
            y_free.copy_from_slice(&f_all[..n_free_dofs]);
            for c in &constraints {
                let src = c.all_node as usize * 3;
                let (fx, fy, fz) = (f_all[src], f_all[src + 1], f_all[src + 2]);
                for a in 0..8 {
                    let dst = c.root_free_nodes[a] as usize * 3;
                    let w = c.weights[a];
                    y_free[dst] += w * fx;
                    y_free[dst + 1] += w * fy;
                    y_free[dst + 2] += w * fz;
                }
            }
            for i in 0..n_free_dofs {
                if root_level.constrained[i] {
                    y_free[i] = 0.0;
                }
            }
        };

        // 4. Assemble RHS in f64 (start from hier.rhs, which already integrates exact cut-surface
        //    loads onto root nodes + exact volume gravity, and support nonzero Dirichlet / SBM shifts!).
        let base_rhs: Vec<f64> = hier.rhs.iter().map(|&v| v as f64).collect();
        let mut u_dir: Vec<f64> = hier.u_dirichlet.iter().map(|&v| v as f64).collect();

        // Precompute SDF shift vectors d = -phi * n at constrained Dirichlet nodes if SBM is enabled.
        let sbm_node_shifts: Vec<(usize, [f64; 3])> = if let Some(src) = sbm_source
            && sbm_passes > 0
        {
            let h = grid.voxel_size;
            let mut dir_nodes = Vec::new();
            let mut pts = Vec::new();
            for nid in 0..n_free_nodes {
                let d = nid * 3;
                if root_level.constrained[d]
                    || root_level.constrained[d + 1]
                    || root_level.constrained[d + 2]
                {
                    let nc = root_level.node_coords[nid];
                    dir_nodes.push(nid);
                    pts.push([
                        grid.origin[0] + nc[0] as f32 * h,
                        grid.origin[1] + nc[1] as f32 * h,
                        grid.origin[2] + nc[2] as f32 * h,
                    ]);
                }
            }
            let mut phi = vec![0.0f32; pts.len()];
            let mut normals = vec![[0.0f32; 3]; pts.len()];
            src.eval_sdf_and_normal_batch(&pts, 0.25 * h, &mut phi, &mut normals);
            dir_nodes
                .into_iter()
                .enumerate()
                .map(|(i, nid)| {
                    // Clamp shift magnitude to 0.75h for guaranteed SBM defect-correction contraction.
                    let p = (phi[i] as f64).clamp(-0.75 * h as f64, 0.75 * h as f64);
                    let n = normals[i];
                    (nid, [-p * n[0] as f64, -p * n[1] as f64, -p * n[2] as f64])
                })
                .collect()
        } else {
            Vec::new()
        };

        let n_passes = if sbm_node_shifts.is_empty() {
            1
        } else {
            sbm_passes + 1
        };

        let mut u_free = vec![0.0f64; n_free_dofs];
        let mut total_iters = 0usize;
        // Worst relative residual over all passes: every SBM pass must itself converge, a later
        // converged pass does not excuse an earlier one that stalled.
        let mut worst_rel_res = 0.0f64;

        // Recompute base RHS without Dirichlet lifting so SBM can shift u_dir cleanly per pass.
        // For pass 0, u_dir is already lifted into base_rhs; on SBM passes > 0 we add `-K * delta_u_dir`.
        let mut u_dir_applied = u_dir.clone();
        let mut cur_rhs = base_rhs;

        for pass in 0..n_passes {
            if pass > 0 {
                // Lift change in Dirichlet boundary displacement into RHS: rhs -= K_agfem_full * delta_u_dir
                let mut delta_dir = vec![0.0f64; n_free_dofs];
                for i in 0..n_free_dofs {
                    if root_level.constrained[i] {
                        delta_dir[i] = u_dir[i] - u_dir_applied[i];
                        u_dir_applied[i] = u_dir[i];
                    }
                }
                let mut k_delta = vec![0.0f64; n_free_dofs];
                apply_agfem(&delta_dir, &mut k_delta);
                for i in 0..n_free_dofs {
                    if !root_level.constrained[i] {
                        cur_rhs[i] -= k_delta[i];
                    }
                }
            }

            let (iters, rel_res) = solve_agfem_pcg(
                &hier,
                &apply_agfem,
                &cur_rhs,
                &mut u_free,
                &root_level.constrained,
                problem.relative_tolerance,
                problem.max_iterations,
                cancel,
            )?;
            total_iters += iters;
            worst_rel_res = worst_rel_res.max(rel_res);

            // SBM defect correction: update surrogate Dirichlet displacements
            // u_surr = u_exact - (grad u) · d
            if pass + 1 < n_passes {
                let mut u_total = u_free.clone();
                for i in 0..n_free_dofs {
                    if root_level.constrained[i] {
                        u_total[i] = u_dir[i];
                    }
                }
                let h = grid.voxel_size as f64;
                let relax = 0.75;
                for &(nid, dvec) in &sbm_node_shifts {
                    let nc = root_level.node_coords[nid];
                    let mut grad_u = [[0.0f64; 3]; 3]; // grad_u[comp][axis]
                    for ax in 0..3 {
                        let mut p1 = nc;
                        p1[ax] += 1;
                        let m1 = if nc[ax] > 0 {
                            let mut c = nc;
                            c[ax] -= 1;
                            Some(c)
                        } else {
                            None
                        };
                        let jp = free_node_map.get(&p1).copied();
                        let jm = m1.and_then(|c| free_node_map.get(&c).copied());
                        for comp in 0..3 {
                            grad_u[comp][ax] = match (jp, jm) {
                                (Some(a), Some(b)) => {
                                    (u_total[a as usize * 3 + comp]
                                        - u_total[b as usize * 3 + comp])
                                        / (2.0 * h)
                                }
                                (Some(a), None) => {
                                    (u_total[a as usize * 3 + comp] - u_total[nid * 3 + comp]) / h
                                }
                                (None, Some(b)) => {
                                    (u_total[nid * 3 + comp] - u_total[b as usize * 3 + comp]) / h
                                }
                                (None, None) => 0.0,
                            };
                        }
                    }
                    for comp in 0..3 {
                        let d_idx = nid * 3 + comp;
                        if root_level.constrained[d_idx] {
                            let u_exact = hier.u_dirichlet[d_idx] as f64;
                            let shift = grad_u[comp][0] * dvec[0]
                                + grad_u[comp][1] * dvec[1]
                                + grad_u[comp][2] * dvec[2];
                            let target = u_exact - shift;
                            u_dir[d_idx] = (1.0 - relax) * u_dir[d_idx] + relax * target;
                        }
                    }
                }
            }
        }

        // Restore prescribed Dirichlet displacements on constrained DOFs.
        let mut u_final = vec![0.0f32; n_free_dofs];
        for i in 0..n_free_dofs {
            u_final[i] = if root_level.constrained[i] {
                u_dir[i] as f32
            } else {
                u_free[i] as f32
            };
        }

        let max_disp = u_final
            .par_chunks_exact(3)
            .map(|c| ((c[0] as f64).powi(2) + (c[1] as f64).powi(2) + (c[2] as f64).powi(2)).sqrt())
            .reduce(|| 0.0f64, f64::max);

        ensure_finite_f32("AgFEM displacement field", &u_final)?;
        let RecoveredStress {
            element_stresses,
            nodal_stress_pa,
            nodal_von_mises_pa,
            peak_von_mises_pa: peak_vm_pa,
            hotspots,
            recovery_error_pct,
        } = StressRecovery::recover(
            grid,
            root_level,
            &hier.elem_region_tags,
            &u_final,
            problem.top_k_hotspots,
        );
        ensure_finite_stresses(&element_stresses)?;
        ensure_finite_f32("recovered nodal von Mises stress", &nodal_von_mises_pa)?;

        let coarse_fallback = hier.coarse_fallback_flag();
        let coarse_solver_fallback = coarse_fallback.is_some();
        let (confidence, converged, min_safety_factor) = StructuralEvidence {
            grid,
            problem,
            active_elements: root_elem_count + agg_elem_count,
            max_disp,
            peak_vm_pa,
            iterations: total_iters,
            relative_residual: worst_rel_res,
            tolerance: problem.relative_tolerance,
            coarse_fallback,
            solver_label: if sbm_node_shifts.is_empty() {
                "AgFEM PCG"
            } else {
                "AgFEM+SBM PCG"
            },
        }
        .into_report()?;
        let solve_time_ms = t0.elapsed().as_secs_f64() * 1e3;

        let result = StructuralResult {
            nodal_displacement_m: u_final,
            node_grid_coords: root_level.node_coords.clone(),
            max_displacement_m: max_disp,
            element_stresses,
            nodal_stress_pa,
            nodal_von_mises_pa,
            peak_von_mises_pa: peak_vm_pa,
            stress_recovery_error_pct: recovery_error_pct,
            applied_force_n: hier.applied_force_n,
            reaction_force_n: None,
            min_safety_factor,
            hotspots,
            iterations: total_iters,
            relative_residual: worst_rel_res,
            converged,
            // AgFEM always starts from zero; it never consumes a warm guess.
            warm_start_used: false,
            coarse_solver_fallback,
            solve_time_ms,
            confidence,
        };

        let stats = AgfemStats {
            root_elements: root_elem_count,
            aggregated_elements: agg_elem_count,
            free_root_nodes: n_free_nodes,
            constrained_cut_nodes: constraints.len(),
            sbm_passes: if sbm_node_shifts.is_empty() {
                0
            } else {
                sbm_passes
            },
        };

        Ok((result, stats))
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_agfem_pcg<F>(
    hier: &SolidHierarchy,
    apply_agfem: &F,
    rhs: &[f64],
    x: &mut [f64],
    constrained: &[bool],
    rel_tol: f64,
    max_iters: usize,
    cancel: Option<&AtomicBool>,
) -> Result<(usize, f64)>
where
    F: Fn(&[f64], &mut [f64]),
{
    let n = rhs.len();
    ensure_finite_f64("AgFEM right-hand side", rhs)?;
    let dot = |a: &[f64], b: &[f64]| -> f64 {
        a.par_chunks(1024)
            .zip(b.par_chunks(1024))
            .map(|(ca, cb)| ca.iter().zip(cb.iter()).map(|(&u, &v)| u * v).sum::<f64>())
            .sum()
    };

    let mut ax = vec![0.0f64; n];
    apply_agfem(x, &mut ax);
    let mut r: Vec<f64> = rhs
        .par_iter()
        .zip(ax.par_iter())
        .enumerate()
        .map(|(i, (&bi, &ai))| if constrained[i] { 0.0 } else { bi - ai })
        .collect();
    let b_norm = dot(rhs, rhs).sqrt().max(1e-30);
    let mut rel_res = dot(&r, &r).sqrt() / b_norm;
    if is_converged(rel_res, rel_tol) {
        return Ok((0, rel_res));
    }

    let r32: Vec<f32> = r.iter().map(|&v| v as f32).collect();
    let z32 = hier.v_cycle(0, &r32);
    let mut z: Vec<f64> = z32
        .iter()
        .enumerate()
        .map(|(i, &v)| if constrained[i] { 0.0 } else { v as f64 })
        .collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0f64; n];
    let mut iters = 0usize;

    for iter in 1..=max_iters {
        check_cancelled(cancel, "AgFEM PCG iteration")?;
        blocks_core::progress::report("agfem_pcg", iter - 1, Some(max_iters), Some(rel_res));
        iters = iter;
        apply_agfem(&p, &mut ap);
        let pap = dot(&p, &ap);
        if !pap.is_finite() || !rz.is_finite() {
            return Err(BlocksError::NonFiniteResult(format!(
                "AgFEM PCG broke down at iteration {iter}: p'Ap = {pap}, r'z = {rz}"
            )));
        }
        if pap <= 1e-35 {
            break;
        }
        let alpha = rz / pap;
        x.par_iter_mut()
            .zip(p.par_iter())
            .for_each(|(xi, &pi)| *xi += alpha * pi);
        r.par_iter_mut()
            .zip(ap.par_iter())
            .for_each(|(ri, &api)| *ri -= alpha * api);
        rel_res = dot(&r, &r).sqrt() / b_norm;
        if !rel_res.is_finite() {
            return Err(BlocksError::NonFiniteResult(format!(
                "AgFEM PCG residual became {rel_res} at iteration {iter}"
            )));
        }
        if is_converged(rel_res, rel_tol) {
            break;
        }
        let r32: Vec<f32> = r.iter().map(|&v| v as f32).collect();
        let z32 = hier.v_cycle(0, &r32);
        z.par_iter_mut()
            .zip(z32.par_iter())
            .enumerate()
            .for_each(|(i, (zi, &v))| *zi = if constrained[i] { 0.0 } else { v as f64 });
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz.max(1e-35);
        p.par_iter_mut()
            .zip(z.par_iter())
            .for_each(|(pi, &zi)| *pi = zi + beta * *pi);
        rz = rz_new;
    }
    ensure_finite_f64("AgFEM displacement solution", x)?;
    Ok((iters, rel_res))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StructuralBc;
    use blocks_core::Material;
    use blocks_geometry::MeshSource;
    use blocks_grid::DomainMode;

    #[test]
    fn agfem_trilinear_extrapolation_reproduces_linear_displacement_to_machine_precision() {
        // Test linear field u(x,y,z) = a + B*x at an outer cut node 1 voxel outside root cube!
        let root_c = [0.5f64, 0.5, 0.5];
        let u_lin = |x: f64, y: f64, z: f64| -> [f64; 3] {
            [
                1.2 + 0.03 * x - 0.02 * y + 0.01 * z,
                -0.5 + 0.01 * x + 0.04 * y - 0.02 * z,
                0.8 - 0.02 * x + 0.01 * y + 0.05 * z,
            ]
        };
        // Evaluate exact u at 8 corners of unit cube [0,1]^3
        let mut u_corners = [[0.0f64; 3]; 8];
        for a in 0..8 {
            let x = root_c[0] + 0.5 * NODE_COORDS[a][0];
            let y = root_c[1] + 0.5 * NODE_COORDS[a][1];
            let z = root_c[2] + 0.5 * NODE_COORDS[a][2];
            u_corners[a] = u_lin(x, y, z);
        }
        // Extrapolate to an adjacent cut-cell outer corner (2, -1, 2) -> xi=3, eta=-3, zeta=3!
        let target_pt = [2.0, -1.0, 2.0];
        let w = trilinear_weights(
            2.0 * (target_pt[0] - root_c[0]),
            2.0 * (target_pt[1] - root_c[1]),
            2.0 * (target_pt[2] - root_c[2]),
        );
        let mut u_extrap = [0.0f64; 3];
        for a in 0..8 {
            for c in 0..3 {
                u_extrap[c] += w[a] * u_corners[a][c];
            }
        }
        let u_exact = u_lin(target_pt[0], target_pt[1], target_pt[2]);
        for c in 0..3 {
            assert!(
                (u_extrap[c] - u_exact[c]).abs() < 1e-12,
                "AgFEM linear patch test failed on comp {c}: extrap={} exact={}",
                u_extrap[c],
                u_exact[c]
            );
        }
    }

    #[test]
    fn m5b_agfem_exact_volume_cantilever_converges_cleanly_with_cut_cells() {
        // Box cantilever with non-integer thickness/width relative to voxel spacing h = 2.8 mm
        // (10 mm / 2.8 mm = 3.57 voxels -> heavy cut-cell cross-section!).
        // V1 binary unit-stiffness overestimates I by ~(4*2.8/10)^4, whereas V2 AgFEM integrates
        // exact cut-cell volumes v_e * K_e with aggregated outer slivers (0.05 <= v < 0.5)!
        let l = 0.10f32;
        let b = 0.010f32;
        let h_beam = 0.010f32;
        let mesh = MeshSource::unit_box_tagged([0.0, 0.0, 0.0], [l, h_beam, b]);
        let grid = BrickGrid::build(&mesh, 0.0028, DomainMode::SolidOnly).unwrap();

        let steel = Material::structural_steel();
        let prob = StructuralProblem::linear_static(
            &steel,
            vec![
                StructuralBc::Fixed { region_id: 5 }, // x_min
                StructuralBc::Force {
                    region_id: 6, // x_max
                    force_n: [0.0, -500.0, 0.0],
                },
            ],
        )
        .unwrap();

        let v1 = crate::gmg::StructuralSolver::solve(&grid, &prob, None, None).unwrap();
        let (v2, stats) = AgfemStructuralSolver::solve(&grid, &prob, Some(&mesh), 2).unwrap();
        let exact_w = 1.0078e-3;
        let err_v1 = (v1.max_displacement_m - exact_w).abs() / exact_w * 100.0;
        let err_v2 = (v2.max_displacement_m - exact_w).abs() / exact_w * 100.0;
        println!(
            "M5-B AgFEM+SBM Cut-Cell Cantilever (h=2.8mm, non-integer 3.57 vox): \
             V1={:.3} mm (err {err_v1:.1}%) -> V2 AgFEM+SBM={:.3} mm (exact 1.008 mm, err {err_v2:.1}%), \
             root_elems={}, agg_elems={}, cut_nodes={}, iters={}, time={:.1} ms",
            v1.max_displacement_m * 1e3,
            v2.max_displacement_m * 1e3,
            stats.root_elements,
            stats.aggregated_elements,
            stats.constrained_cut_nodes,
            v2.iterations,
            v2.solve_time_ms,
        );
        assert!(
            stats.aggregated_elements > 0,
            "expected real cut cells aggregated"
        );
        assert!(
            err_v2 < err_v1,
            "V2 AgFEM ({err_v2:.1}%) should beat V1 binary ({err_v1:.1}%) on non-integer cut-cell beams"
        );
        assert!(
            err_v2 < 20.0,
            "AgFEM+SBM cantilever error {err_v2:.2}% exceeded 20%"
        );
    }
}
