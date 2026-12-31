//! V2 2-Level Local Patch Refinement (Global-Local Submodeling) for `blocks-solid`.
//!
//! Automatically takes any top-K stress hotspot (e.g., hole wall, fillet, or notch) from a fast
//! coarse global solve (`h`), builds a localized `h/2` fine `BrickGrid` strictly around the
//! hotspot, transfers the converged global displacement `u_h` as exact trilinearly interpolated
//! Dirichlet BCs on interior cut faces of the patch perimeter, and re-solves the `h/2` patch
//! in ~40–150 ms—dramatically sharpening peak stress accuracy without an 8× full-domain solve!

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{
    Aabb, BlocksError, FeatureRegion, Hotspot, Result, check_cancelled, ensure_finite_scalar,
    is_unconverged,
};
use blocks_geometry::{GeometrySource, IntervalClass};
use blocks_gpu::WgpuBackend;
use blocks_grid::{BrickGrid, DomainMode};

use crate::gmg::{SolidHierarchy, StructuralResult};
use crate::model::StructuralProblem;
use crate::stress::StressRecovery;

/// Summary of one localized `h -> h/2` submodel patch solve around a hotspot.
#[derive(Clone, Debug)]
pub struct PatchRefinementResult {
    pub hotspot_rank: usize,
    pub patch_bounds: Aabb,
    pub coarse_voxel_size_m: f32,
    pub fine_voxel_size_m: f32,
    pub fine_active_elements: usize,
    pub coarse_peak_vm_pa: f64,
    pub fine_peak_vm_pa: f64,
    /// Two-level Richardson stress change `|sigma_{h/2} - sigma_h| / max(sigma_{h/2}, 1) * 100%`.
    pub stress_delta_pct: f32,
    pub refined_hotspot: Hotspot,
    pub iterations: usize,
    /// Relative residual of the fine patch PCG solve.
    pub relative_residual: f64,
    /// `true` only when the patch solve met its tolerance. An unconverged patch is returned as
    /// `BlocksError::SolverFailure` by the refiner, so a returned result always has `true`.
    pub converged: bool,
    pub solve_time_ms: f64,
}

/// Wrapper cropping any `GeometrySource` (Fidget SDF or MeshSource) to a local patch AABB
/// by intersecting its SDF with the patch bounding box so `BrickGrid::build` allocates ONLY
/// bricks inside the refinement patch!
struct CroppedGeometrySource<'a> {
    inner: &'a dyn GeometrySource,
    clip_box: Aabb,
    hash: u64,
}

impl<'a> CroppedGeometrySource<'a> {
    fn new(inner: &'a dyn GeometrySource, clip_box: Aabb) -> Self {
        let mut h = inner.content_hash() ^ 0x9E37_79B9_7F4A_7C15;
        for v in clip_box.min.iter().chain(clip_box.max.iter()) {
            h = h.wrapping_mul(0x100000001b3) ^ (v.to_bits() as u64);
        }
        Self {
            inner,
            clip_box,
            hash: h,
        }
    }

    #[inline]
    fn box_sdf(&self, p: [f32; 3]) -> f32 {
        let cx = 0.5 * (self.clip_box.min[0] + self.clip_box.max[0]);
        let cy = 0.5 * (self.clip_box.min[1] + self.clip_box.max[1]);
        let cz = 0.5 * (self.clip_box.min[2] + self.clip_box.max[2]);
        let hx = 0.5 * (self.clip_box.max[0] - self.clip_box.min[0]);
        let hy = 0.5 * (self.clip_box.max[1] - self.clip_box.min[1]);
        let hz = 0.5 * (self.clip_box.max[2] - self.clip_box.min[2]);
        let qx = (p[0] - cx).abs() - hx;
        let qy = (p[1] - cy).abs() - hy;
        let qz = (p[2] - cz).abs() - hz;
        (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt()
            + qx.max(qy).max(qz).min(0.0)
    }
}

impl<'a> GeometrySource for CroppedGeometrySource<'a> {
    fn bounds(&self) -> Aabb {
        let b = self.inner.bounds();
        Aabb::new(
            [
                b.min[0].max(self.clip_box.min[0]),
                b.min[1].max(self.clip_box.min[1]),
                b.min[2].max(self.clip_box.min[2]),
            ],
            [
                b.max[0].min(self.clip_box.max[0]),
                b.max[1].min(self.clip_box.max[1]),
                b.max[2].min(self.clip_box.max[2]),
            ],
        )
    }

    fn content_hash(&self) -> u64 {
        self.hash
    }

    fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
        let c = self.clip_box.padded(margin);
        if aabb.max[0] < c.min[0]
            || aabb.min[0] > c.max[0]
            || aabb.max[1] < c.min[1]
            || aabb.min[1] > c.max[1]
            || aabb.max[2] < c.min[2]
            || aabb.min[2] > c.max[2]
        {
            return IntervalClass::CompletelyOutside;
        }
        let inner_cls = self.inner.classify_aabb(aabb, margin);
        if inner_cls == IntervalClass::CompletelyOutside {
            return IntervalClass::CompletelyOutside;
        }
        // Check if strictly inside clip_box as well
        let inside_clip = aabb.min[0] > self.clip_box.min[0] + margin
            && aabb.max[0] < self.clip_box.max[0] - margin
            && aabb.min[1] > self.clip_box.min[1] + margin
            && aabb.max[1] < self.clip_box.max[1] - margin
            && aabb.min[2] > self.clip_box.min[2] + margin
            && aabb.max[2] < self.clip_box.max[2] - margin;
        if inner_cls == IntervalClass::CompletelyInside && inside_clip {
            IntervalClass::CompletelyInside
        } else {
            IntervalClass::Intersecting
        }
    }

    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        self.inner.eval_sdf_batch(points, out_phi);
        for (p, phi) in points.iter().zip(out_phi.iter_mut()) {
            *phi = phi.max(self.box_sdf(*p));
        }
    }

    fn feature_regions(&self) -> &[FeatureRegion] {
        self.inner.feature_regions()
    }

    fn tag_boundary_voxels(
        &self,
        points: &[[f32; 3]],
        normals: &[[f32; 3]],
        voxel_size: f32,
        out_tags: &mut [u16],
    ) {
        self.inner
            .tag_boundary_voxels(points, normals, voxel_size, out_tags);
        // Clear region tags on artificial patch cut faces (where box_sdf > inner_sdf)
        let mut inner_phi = vec![0.0f32; points.len()];
        self.inner.eval_sdf_batch(points, &mut inner_phi);
        for (i, p) in points.iter().enumerate() {
            if self.box_sdf(*p) > inner_phi[i] + 0.25 * voxel_size {
                out_tags[i] = 0;
            }
        }
    }
}

pub struct LocalPatchRefiner;

impl LocalPatchRefiner {
    /// Refine a single hotspot from a converged global `StructuralResult` at `h_fine = h / 2.0`.
    ///
    /// - `half_width_voxels`: patch half-extent in coarse voxels around the hotspot (default `5.0`).
    pub fn refine_hotspot(
        coarse_grid: &BrickGrid,
        source: &dyn GeometrySource,
        problem: &StructuralProblem,
        coarse_result: &StructuralResult,
        hotspot_idx: usize,
        half_width_voxels: f32,
        gpu: Option<&WgpuBackend>,
    ) -> Result<PatchRefinementResult> {
        Self::refine_hotspot_cancellable(
            coarse_grid,
            source,
            problem,
            coarse_result,
            hotspot_idx,
            half_width_voxels,
            gpu,
            None,
        )
    }

    /// [`Self::refine_hotspot`] with cooperative cancellation (polled every patch PCG iteration).
    #[allow(clippy::too_many_arguments)]
    pub fn refine_hotspot_cancellable(
        coarse_grid: &BrickGrid,
        source: &dyn GeometrySource,
        problem: &StructuralProblem,
        coarse_result: &StructuralResult,
        hotspot_idx: usize,
        half_width_voxels: f32,
        _gpu: Option<&WgpuBackend>,
        cancel: Option<&AtomicBool>,
    ) -> Result<PatchRefinementResult> {
        if !coarse_result.converged {
            return Err(BlocksError::SolverFailure(
                "cannot refine a hotspot of an unconverged global solve".into(),
            ));
        }
        let hs = coarse_result.hotspots.get(hotspot_idx).ok_or_else(|| {
            BlocksError::InvalidParameter(format!(
                "hotspot index {hotspot_idx} out of bounds (len {})",
                coarse_result.hotspots.len()
            ))
        })?;

        let h_c = coarse_grid.voxel_size;
        let hw = half_width_voxels.max(3.5) * h_c;
        let b = source.bounds();
        // Expand full thickness if part is thin along an axis (<= 2.2 * hw), else crop around hotspot.
        let mut pmin = [0.0f32; 3];
        let mut pmax = [0.0f32; 3];
        for ax in 0..3 {
            if b.max[ax] - b.min[ax] <= 2.2 * hw {
                pmin[ax] = b.min[ax] - h_c;
                pmax[ax] = b.max[ax] + h_c;
            } else {
                pmin[ax] = (hs.position_m[ax] - hw).max(b.min[ax] - h_c);
                pmax[ax] = (hs.position_m[ax] + hw).min(b.max[ax] + h_c);
            }
        }
        Self::refine_box_cancellable(
            coarse_grid,
            source,
            problem,
            coarse_result,
            Aabb::new(pmin, pmax),
            hs.rank,
            hs.value_si,
            cancel,
        )
    }

    /// Refine an explicit world-space `patch_bounds` AABB at `h_fine = h / 2.0` using exact
    /// global-to-local trilinear displacement transfer on interior cut faces.
    pub fn refine_box(
        coarse_grid: &BrickGrid,
        source: &dyn GeometrySource,
        problem: &StructuralProblem,
        coarse_result: &StructuralResult,
        patch_bounds: Aabb,
        hotspot_rank: usize,
        coarse_peak_vm_pa: f64,
    ) -> Result<PatchRefinementResult> {
        Self::refine_box_cancellable(
            coarse_grid,
            source,
            problem,
            coarse_result,
            patch_bounds,
            hotspot_rank,
            coarse_peak_vm_pa,
            None,
        )
    }

    /// [`Self::refine_box`] with cooperative cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_box_cancellable(
        coarse_grid: &BrickGrid,
        source: &dyn GeometrySource,
        problem: &StructuralProblem,
        coarse_result: &StructuralResult,
        patch_bounds: Aabb,
        hotspot_rank: usize,
        coarse_peak_vm_pa: f64,
        cancel: Option<&AtomicBool>,
    ) -> Result<PatchRefinementResult> {
        check_cancelled(cancel, "before patch refinement")?;
        let t0 = Instant::now();
        let h_c = coarse_grid.voxel_size;
        let h_f = 0.5 * h_c;

        // 1. Build localized h/2 BrickGrid restricted to `patch_bounds`.
        let cropped = CroppedGeometrySource::new(source, patch_bounds);
        let fine_grid = BrickGrid::build(&cropped, h_f, DomainMode::SolidOnly)?;

        // 2. Build fast lookup from coarse integer grid node `[nx, ny, nz]` -> coarse node index.
        let mut coarse_node_map: HashMap<[u32; 3], usize> =
            HashMap::with_capacity(coarse_result.node_grid_coords.len() * 2);
        for (i, &nc) in coarse_result.node_grid_coords.iter().enumerate() {
            coarse_node_map.insert(nc, i);
        }

        // Trilinearly interpolate global displacement `u_h(p)` at any world point `p`.
        let interp_coarse_u = |p: [f32; 3]| -> [f32; 3] {
            let fx = (p[0] - coarse_grid.origin[0]) / h_c;
            let fy = (p[1] - coarse_grid.origin[1]) / h_c;
            let fz = (p[2] - coarse_grid.origin[2]) / h_c;
            let ix = fx.floor().max(0.0) as u32;
            let iy = fy.floor().max(0.0) as u32;
            let iz = fz.floor().max(0.0) as u32;
            let tx = (fx - ix as f32).clamp(0.0, 1.0);
            let ty = (fy - iy as f32).clamp(0.0, 1.0);
            let tz = (fz - iz as f32).clamp(0.0, 1.0);

            let mut u = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for oz in 0..2u32 {
                let wz = if oz == 0 { 1.0 - tz } else { tz };
                for oy in 0..2u32 {
                    let wy = if oy == 0 { 1.0 - ty } else { ty };
                    for ox in 0..2u32 {
                        let wx = if ox == 0 { 1.0 - tx } else { tx };
                        let w = wx * wy * wz;
                        if let Some(&cid) = coarse_node_map.get(&[ix + ox, iy + oy, iz + oz]) {
                            u[0] += w * coarse_result.nodal_displacement_m[cid * 3];
                            u[1] += w * coarse_result.nodal_displacement_m[cid * 3 + 1];
                            u[2] += w * coarse_result.nodal_displacement_m[cid * 3 + 2];
                            w_sum += w;
                        }
                    }
                }
            }
            if w_sum > 1e-6 {
                [u[0] / w_sum, u[1] / w_sum, u[2] / w_sum]
            } else {
                // Fallback: nearest coarse node in a 3x3x3 cell search
                let mut best_d2 = f32::INFINITY;
                let mut best_u = [0.0f32; 3];
                for dz in -1i32..=2 {
                    for dy in -1i32..=2 {
                        for dx in -1i32..=2 {
                            let (nx, ny, nz) = (ix as i32 + dx, iy as i32 + dy, iz as i32 + dz);
                            if nx < 0 || ny < 0 || nz < 0 {
                                continue;
                            }
                            if let Some(&cid) =
                                coarse_node_map.get(&[nx as u32, ny as u32, nz as u32])
                            {
                                let d2 = (nx as f32 - fx).powi(2)
                                    + (ny as f32 - fy).powi(2)
                                    + (nz as f32 - fz).powi(2);
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_u = [
                                        coarse_result.nodal_displacement_m[cid * 3],
                                        coarse_result.nodal_displacement_m[cid * 3 + 1],
                                        coarse_result.nodal_displacement_m[cid * 3 + 2],
                                    ];
                                }
                            }
                        }
                    }
                }
                best_u
            }
        };

        // 3. Build fine patch SolidHierarchy with original BCs (filter out external loads that don't
        //    touch the patch) and pin every interior-cut patch perimeter node to `u_h(p)`!
        let mut hier = SolidHierarchy::build(&fine_grid, problem)?;
        let fine = &mut hier.levels[0];
        let n_dofs = fine.num_nodes * 3;
        let geom_bounds = source.bounds();

        // Detect which patch faces actually slice through solid interior (vs extending outside geometry).
        let cut_min = [
            patch_bounds.min[0] > geom_bounds.min[0] + 0.5 * h_c,
            patch_bounds.min[1] > geom_bounds.min[1] + 0.5 * h_c,
            patch_bounds.min[2] > geom_bounds.min[2] + 0.5 * h_c,
        ];
        let cut_max = [
            patch_bounds.max[0] < geom_bounds.max[0] - 0.5 * h_c,
            patch_bounds.max[1] < geom_bounds.max[1] - 0.5 * h_c,
            patch_bounds.max[2] < geom_bounds.max[2] - 0.5 * h_c,
        ];

        let tol = 1.15 * h_f;
        let mut patch_dir_mask = vec![false; fine.num_nodes];
        let mut added_dir = vec![0.0f32; n_dofs];
        for (nid, &nc) in fine.node_coords.iter().enumerate() {
            let p = [
                fine_grid.origin[0] + nc[0] as f32 * h_f,
                fine_grid.origin[1] + nc[1] as f32 * h_f,
                fine_grid.origin[2] + nc[2] as f32 * h_f,
            ];
            let on_cut_face = (0..3).any(|ax| {
                (cut_min[ax] && (p[ax] - patch_bounds.min[ax]).abs() <= tol)
                    || (cut_max[ax] && (p[ax] - patch_bounds.max[ax]).abs() <= tol)
            });
            if on_cut_face {
                patch_dir_mask[nid] = true;
                let u_val = interp_coarse_u(p);
                for comp in 0..3 {
                    let d = nid * 3 + comp;
                    if !fine.constrained[d] {
                        fine.constrained[d] = true;
                        hier.u_dirichlet[d] = u_val[comp];
                        added_dir[d] = u_val[comp];
                    }
                }
            }
        }

        // Lift newly prescribed patch-perimeter displacements into fine RHS (`rhs -= K * u_dir_added`)
        // and rebuild GMG coarse levels with updated constraints.
        let mut k_udir = vec![0.0f64; n_dofs];
        let added64: Vec<f64> = added_dir.iter().map(|&v| v as f64).collect();
        // Temporarily evaluate unconstrained K * added_dir using element loop:
        {
            let k = &fine.elem_ref.k_condensed_f64;
            for (nids, &scale) in fine.colored_nodes.iter().zip(fine.colored_scales.iter()) {
                let s = scale as f64;
                let mut ue = [0.0f64; 24];
                for n in 0..8 {
                    let d = nids[n] as usize * 3;
                    ue[n * 3] = added64[d];
                    ue[n * 3 + 1] = added64[d + 1];
                    ue[n * 3 + 2] = added64[d + 2];
                }
                for i in 0..8 {
                    let d = nids[i] as usize * 3;
                    for c in 0..3 {
                        let row = (i * 3 + c) * 24;
                        let mut acc = 0.0;
                        for j in 0..24 {
                            acc += k[row + j] * ue[j];
                        }
                        k_udir[d + c] += s * acc;
                    }
                }
            }
        }
        for i in 0..n_dofs {
            if fine.constrained[i] {
                hier.rhs[i] = 0.0;
            } else {
                hier.rhs[i] -= k_udir[i] as f32;
            }
        }
        // Rebuild coarse GMG levels so coarse constraints match the patch Dirichlet faces!
        hier.rebuild_coarse_levels(problem);

        // Warm-start the fine patch directly from the interpolated global displacement `u_h`!
        let mut init_u = vec![0.0f32; n_dofs];
        for (nid, &nc) in hier.levels[0].node_coords.iter().enumerate() {
            let p = [
                fine_grid.origin[0] + nc[0] as f32 * h_f,
                fine_grid.origin[1] + nc[1] as f32 * h_f,
                fine_grid.origin[2] + nc[2] as f32 * h_f,
            ];
            let u = interp_coarse_u(p);
            for comp in 0..3 {
                let d = nid * 3 + comp;
                init_u[d] = if hier.levels[0].constrained[d] {
                    0.0
                } else {
                    u[comp]
                };
            }
        }

        // 4. Solve fine h/2 patch via Hybrid GMG-PCG!
        let patch_tol = problem.relative_tolerance.min(1e-3);
        let (mut u_fine, outcome) = hier.solve_pcg(
            &hier.rhs,
            Some(&init_u),
            patch_tol,
            problem.max_iterations,
            None,
            cancel,
        )?;
        let iters = outcome.iterations;
        // Propagate the inner residual: a patch that did not converge has no refined stress.
        if is_unconverged(outcome.relative_residual, patch_tol) {
            return Err(BlocksError::SolverFailure(format!(
                "h/2 patch solve for hotspot {hotspot_rank} stopped at rel_res={:.2e} (tolerance {patch_tol:.1e}) after {iters} iterations",
                outcome.relative_residual
            )));
        }
        for i in 0..n_dofs {
            if hier.levels[0].constrained[i] {
                u_fine[i] = hier.u_dirichlet[i];
            }
        }

        // 5. Recover fine h/2 SPR stresses strictly away from artificial cut-perimeter nodes
        //    (Saint-Venant interior window >= 1.5*h_c inside cut faces).
        let (_stresses, _raw_peak, fine_hotspots) = StressRecovery::recover(
            &fine_grid,
            &hier.levels[0],
            &hier.elem_region_tags,
            &u_fine,
            8,
        );

        let margin = 1.5 * h_c;
        let is_interior_valid = |pos: [f32; 3]| -> bool {
            (0..3).all(|ax| {
                (!cut_min[ax] || pos[ax] >= patch_bounds.min[ax] + margin)
                    && (!cut_max[ax] || pos[ax] <= patch_bounds.max[ax] - margin)
            })
        };

        let refined_hs = fine_hotspots
            .into_iter()
            .find(|h| is_interior_valid(h.position_m))
            // No fine hotspot inside the Saint-Venant-valid window means the patch produced no
            // usable refined stress. Returning the coarse peak here would report a refinement
            // with a 0% change that never happened.
            .ok_or_else(|| {
                BlocksError::SolverFailure(format!(
                    "h/2 patch for hotspot {hotspot_rank} has no stress sample at least {margin:.3e} m inside its cut faces; the patch is too small to refine this hotspot"
                ))
            })?;

        let fine_peak = ensure_finite_scalar("refined patch peak von Mises", refined_hs.value_si)?;
        let stress_delta_pct =
            ((fine_peak - coarse_peak_vm_pa).abs() / fine_peak.max(1.0) * 100.0) as f32;
        let solve_time_ms = t0.elapsed().as_secs_f64() * 1e3;

        Ok(PatchRefinementResult {
            hotspot_rank,
            patch_bounds,
            coarse_voxel_size_m: h_c,
            fine_voxel_size_m: h_f,
            fine_active_elements: hier.levels[0].colored_nodes.len(),
            coarse_peak_vm_pa,
            fine_peak_vm_pa: fine_peak,
            stress_delta_pct,
            refined_hotspot: Hotspot {
                rank: hotspot_rank,
                ..refined_hs
            },
            iterations: iters,
            relative_residual: outcome.relative_residual,
            converged: true,
            solve_time_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gmg::StructuralSolver;
    use crate::model::StructuralBc;
    use blocks_core::{FeatureRegion, Material};

    /// Plate with central circular hole (Kirsch benchmark, D/W = 0.2, Roark K_t = 3.14).
    struct PlateWithHoleSdf {
        half_len: f32,
        half_w: f32,
        half_t: f32,
        hole_r: f32,
        regions: Vec<FeatureRegion>,
    }

    impl PlateWithHoleSdf {
        fn new() -> Self {
            Self {
                half_len: 0.060,
                half_w: 0.030,
                half_t: 0.004,
                hole_r: 0.006,
                regions: vec![
                    FeatureRegion {
                        id: 1,
                        name: "x_min".into(),
                        entity_ref: Some("b1:F01".into()),
                    },
                    FeatureRegion {
                        id: 2,
                        name: "x_max".into(),
                        entity_ref: Some("b1:F02".into()),
                    },
                    FeatureRegion {
                        id: 3,
                        name: "hole_wall".into(),
                        entity_ref: Some("b1:F03".into()),
                    },
                ],
            }
        }
    }

    impl GeometrySource for PlateWithHoleSdf {
        fn bounds(&self) -> Aabb {
            Aabb::new(
                [-self.half_len, -self.half_w, -self.half_t],
                [self.half_len, self.half_w, self.half_t],
            )
        }
        fn content_hash(&self) -> u64 {
            0x5112_401E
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
            for (p, out) in points.iter().zip(out_phi.iter_mut()) {
                let dx = p[0].abs() - self.half_len;
                let dy = p[1].abs() - self.half_w;
                let dz = p[2].abs() - self.half_t;
                let box_d = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2) + dz.max(0.0).powi(2))
                    .sqrt()
                    + dx.max(dy).max(dz).min(0.0);
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let hole_d = self.hole_r - r; // positive inside hole (subtracted from plate)
                *out = box_d.max(hole_d);
            }
        }
        fn feature_regions(&self) -> &[FeatureRegion] {
            &self.regions
        }
        fn tag_boundary_voxels(
            &self,
            points: &[[f32; 3]],
            normals: &[[f32; 3]],
            voxel_size: f32,
            out_tags: &mut [u16],
        ) {
            // A voxel belongs to an end face or the hole wall only when it is within tolerance of
            // that surface AND its normal is dominated by that surface's normal. (Tagging
            // everything within 1.1 h of the end plane also swept in the strips of the four
            // lateral faces, which on this 8 mm plate hold almost as much area as the end face;
            // the area-conservative traction then pulled on them too.)
            const MIN_ALIGNMENT: f32 = 0.7;
            let tol = 1.1 * voxel_size;
            for ((p, n), tag) in points.iter().zip(normals).zip(out_tags.iter_mut()) {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt().max(1e-12);
                // The plate's outward normal on the hole wall points at the hole axis.
                let n_hole = -(n[0] * p[0] + n[1] * p[1]) / r;
                *tag = if (p[0] + self.half_len).abs() < tol && -n[0] >= MIN_ALIGNMENT {
                    1
                } else if (p[0] - self.half_len).abs() < tol && n[0] >= MIN_ALIGNMENT {
                    2
                } else if (r - self.hole_r).abs() < tol && n_hole >= MIN_ALIGNMENT {
                    3
                } else {
                    0
                };
            }
        }
    }

    #[test]
    fn m5c_local_patch_refinement_sharpens_kirsch_hole_kt_within_10_percent() {
        let plate = PlateWithHoleSdf::new();
        let h_coarse = 0.0016f32;
        let coarse_grid = BrickGrid::build(&plate, h_coarse, DomainMode::SolidOnly).unwrap();
        let steel = Material::structural_steel();
        let sigma_nom = 50.0e6f64; // 50 MPa far-field tension
        let prob = StructuralProblem::linear_static(
            &steel,
            vec![
                StructuralBc::Fixed { region_id: 1 },
                StructuralBc::Traction {
                    region_id: 2,
                    traction_pa: [sigma_nom, 0.0, 0.0],
                },
            ],
        )
        .unwrap();

        // 1. Fast coarse global solve (h = 2 mm)
        let coarse_res = StructuralSolver::solve(&coarse_grid, &prob, None, None).unwrap();
        let kt_coarse = coarse_res.peak_von_mises_pa / sigma_nom;
        #[allow(clippy::approx_constant)] // a stress-concentration factor, not pi
        let kt_roark = 3.14;
        let err_coarse = (kt_coarse - kt_roark).abs() / kt_roark * 100.0;

        // 2. Automatic 2-Level Local Patch Refinement (h/2 = 1 mm) around top hotspot!
        let patch = LocalPatchRefiner::refine_hotspot(
            &coarse_grid,
            &plate,
            &prob,
            &coarse_res,
            0,
            7.0,
            None,
        )
        .unwrap();
        let kt_fine = patch.fine_peak_vm_pa / sigma_nom;
        let err_fine = (kt_fine - kt_roark).abs() / kt_roark * 100.0;

        println!(
            "M5-C 2-Level Local Patch Refinement (Kirsch Hole, h={:.1}mm -> h/2={:.1}mm): \
             coarse K_t={kt_coarse:.2} (err {err_coarse:.1}%, {:.1} ms) -> \
             patch K_t={kt_fine:.2} (Roark {kt_roark:.2}, err {err_fine:.1}%, {:.1} ms, {} fine elems), \
             hotspot_region={:?}/{:?}",
            h_coarse * 1e3,
            patch.fine_voxel_size_m * 1e3,
            coarse_res.solve_time_ms,
            patch.solve_time_ms,
            patch.fine_active_elements,
            patch.refined_hotspot.region_name,
            patch.refined_hotspot.entity_ref,
        );

        assert!(
            err_fine < 10.0,
            "M5-C refined Kirsch K_t error {err_fine:.1}% exceeded 10% V2 target!"
        );
        assert_eq!(patch.refined_hotspot.entity_ref.as_deref(), Some("b1:F03"));
    }
}
