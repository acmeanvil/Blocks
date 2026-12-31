//! Flat 2-level `8³` brick-sparse grid with precomputed 27-neighbor brick adjacency.

use blocks_core::{
    Aabb, BlocksError, FeatureRegion, GeometryResolutionReport, MIN_RESOLVED_WALL_VOXELS, Result,
    pack_oct_normal, unpack_oct_normal,
};
use blocks_geometry::{GeometrySource, IntervalClass};
use rayon::prelude::*;

use crate::cutcell::cube_plane_vol_area;

pub const BRICK_DIM: usize = 8;
pub const BRICK_VOL: usize = BRICK_DIM * BRICK_DIM * BRICK_DIM; // 512
pub const EMPTY_BRICK: u32 = u32::MAX;

pub const CELL_VOID: u8 = 0;
pub const CELL_INTERIOR_SOLID: u8 = 1;
pub const CELL_CUT_BOUNDARY: u8 = 2;
pub const CELL_INTERIOR_FLUID: u8 = 3;

#[inline]
pub const fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
    lx + BRICK_DIM * (ly + BRICK_DIM * lz)
}

#[inline]
pub const fn pack_flags_region(region_id: u16, cell_class: u8, bc_mask: u8) -> u32 {
    (region_id as u32) | ((cell_class as u32) << 16) | ((bc_mask as u32) << 24)
}

#[inline]
pub const fn unpack_region_id(flags_region: u32) -> u16 {
    (flags_region & 0xFFFF) as u16
}

#[inline]
pub const fn unpack_cell_class(flags_region: u32) -> u8 {
    ((flags_region >> 16) & 0xFF) as u8
}

/// Controls which spatial region is populated with active `8³` bricks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DomainMode {
    /// Allocate bricks only where solid or cut-boundary voxels exist (Structural & Thermal GMG).
    SolidOnly,
    /// Allocate bricks across an explicit fluid/CHT analysis box (containing both solid and fluid bricks).
    SolidAndFluid { domain_bounds: Aabb },
}

#[derive(Clone, Debug, PartialEq)]
pub struct GridStats {
    pub brick_dims: [u32; 3],
    pub total_brick_slots: usize,
    pub active_bricks: usize,
    pub interior_solid_voxels: usize,
    pub cut_boundary_voxels: usize,
    pub interior_fluid_voxels: usize,
    pub bricks_culled_by_interval: usize,
    pub bricks_fast_filled_interior: usize,
    /// Thickness of the thinnest region in voxels (see [`WallThicknessEstimate`]), from
    /// [`BrickGrid::estimate_wall_thickness`] (`None` when the grid has no cut-boundary voxels).
    pub min_wall_voxels: Option<f32>,
    /// Region ids (`0` = untagged) owning at least one sampled wall thinner than two voxels.
    pub thin_wall_region_ids: Vec<u16>,
}

/// Result of the wall-thickness survey: exact and per region on a surface mesh, ray-marched
/// through the SDF otherwise.
#[derive(Clone, Debug, PartialEq)]
pub struct WallThicknessEstimate {
    /// Thickness behind the thinnest region of a mesh; for an SDF, the 5th percentile over the
    /// whole surface, capped at the 8-voxel march length.
    pub p5_voxels: f32,
    /// Region ids (`0` = untagged) of the samples thinner than two voxels, sorted and unique.
    pub thin_region_ids: Vec<u16>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DirtyUpdateReport {
    pub dirty_brick_ids: Vec<u32>,
    pub unchanged_bricks: usize,
    pub rebuilt_topology: bool,
}

/// Contiguous Structure-of-Arrays (SoA) `8³` brick-sparse grid shared zero-copy across
/// Track A (GMG) and Track B (LBM).
#[derive(Clone, Debug)]
pub struct BrickGrid {
    pub origin: [f32; 3],
    pub voxel_size: f32,
    pub brick_dims: [u32; 3],
    pub mode: DomainMode,
    pub geometry_hash: u64,
    /// Maps coarse brick index `bx + nx*(by + ny*bz)` -> dense `brick_id` or `EMPTY_BRICK`.
    pub coarse_dir: Vec<u32>,
    /// Maps dense `brick_id` -> coarse brick coordinates `[bx, by, bz]`.
    pub brick_coords: Vec<[u32; 3]>,
    /// Precomputed 27-neighbor dense brick indices (`(dz+1)*9 + (dy+1)*3 + (dx+1)`; index 13 = self).
    pub brick_adj: Vec<[u32; 27]>,

    // Contiguous SoA per-voxel buffers (length = `active_bricks * 512`):
    pub phi: Vec<f32>,
    pub vol_frac: Vec<f32>,
    pub surf_area: Vec<f32>,
    pub surf_normal_oct: Vec<u32>,
    pub flags_region: Vec<u32>,
    pub material_id: Vec<u16>,

    pub regions: Vec<FeatureRegion>,
    pub stats: GridStats,
}

struct BrickEvalResult {
    coord: [u32; 3],
    has_active: bool,
    fast_interior: bool,
    interior_solid: usize,
    cut_boundary: usize,
    interior_fluid: usize,
    phi: [f32; BRICK_VOL],
    vol_frac: [f32; BRICK_VOL],
    surf_area: [f32; BRICK_VOL],
    surf_normal_oct: [u32; BRICK_VOL],
    flags_region: [u32; BRICK_VOL],
}

impl BrickGrid {
    /// Build a brick-sparse grid from any `GeometrySource` (Fidget SDF or Mesh-to-SDF).
    pub fn build(source: &dyn GeometrySource, voxel_size: f32, mode: DomainMode) -> Result<Self> {
        if !voxel_size.is_finite() || voxel_size <= 0.0 {
            return Err(BlocksError::InvalidParameter(
                "voxel_size must be finite and positive".into(),
            ));
        }

        // Bounds, scale and boundedness of the source are checked before anything is allocated.
        source.validate()?;

        // Use a fractional padding offset (2.371 * h) so axis-aligned CAD faces slice cleanly
        // through boundary voxel interiors rather than straddling voxel faces at d_norm = ±0.5.
        let domain = match mode {
            DomainMode::SolidOnly => source.bounds().padded(2.371 * voxel_size),
            DomainMode::SolidAndFluid { domain_bounds } => domain_bounds,
        };
        if domain.is_empty() {
            return Err(BlocksError::EmptyDomain);
        }

        let brick_edge = voxel_size * BRICK_DIM as f32;
        let size = domain.size();
        let nx = ((size[0] / brick_edge).ceil() as u32).max(1);
        let ny = ((size[1] / brick_edge).ceil() as u32).max(1);
        let nz = ((size[2] / brick_edge).ceil() as u32).max(1);
        let brick_dims = [nx, ny, nz];
        let origin = domain.min;
        let total_slots = (nx as usize) * (ny as usize) * (nz as usize);

        // Half-diagonal of a voxel cube: sqrt(3)/2 * h (exact cut-cell bandwidth).
        let cut_margin = 0.87 * voxel_size;

        // Phase 1: Parallel coarse classification of every brick slot.
        let slot_coords: Vec<[u32; 3]> = (0..nz)
            .flat_map(|bz| (0..ny).flat_map(move |by| (0..nx).map(move |bx| [bx, by, bz])))
            .collect();

        let classes: Vec<IntervalClass> = slot_coords
            .par_iter()
            .map(|&coord| {
                let aabb = brick_world_aabb(origin, brick_edge, coord);
                source.classify_aabb(aabb, cut_margin)
            })
            .collect();

        let mut bricks_culled_by_interval = 0usize;
        let mut candidate_bricks: Vec<([u32; 3], IntervalClass)> = Vec::new();
        for (&coord, &class) in slot_coords.iter().zip(classes.iter()) {
            match (mode, class) {
                (DomainMode::SolidOnly, IntervalClass::CompletelyOutside) => {
                    bricks_culled_by_interval += 1;
                }
                _ => candidate_bricks.push((coord, class)),
            }
        }

        // Phase 2: Parallel brick evaluation (fast-fill pure interior/fluid bricks; full SDF only on intersecting!).
        let evaluated: Vec<BrickEvalResult> = candidate_bricks
            .par_iter()
            .map(|&(coord, class)| {
                eval_single_brick(source, origin, voxel_size, coord, class, mode)
            })
            .collect();

        ensure_evaluated(source, evaluated.iter())?;

        // Phase 3: Compact active bricks into contiguous SoA arrays and build coarse_dir + 27-neighbor adjacency.
        let mut coarse_dir = vec![EMPTY_BRICK; total_slots];
        let mut brick_coords = Vec::new();
        let mut active_results = Vec::new();

        let mut interior_solid_voxels = 0usize;
        let mut cut_boundary_voxels = 0usize;
        let mut interior_fluid_voxels = 0usize;
        let mut bricks_fast_filled_interior = 0usize;

        for res in evaluated {
            if !res.has_active {
                continue;
            }
            let bid = brick_coords.len() as u32;
            let slot = coarse_slot(res.coord, brick_dims);
            coarse_dir[slot] = bid;
            brick_coords.push(res.coord);
            interior_solid_voxels += res.interior_solid;
            cut_boundary_voxels += res.cut_boundary;
            interior_fluid_voxels += res.interior_fluid;
            if res.fast_interior {
                bricks_fast_filled_interior += 1;
            }
            active_results.push(res);
        }

        let active_bricks = brick_coords.len();
        if active_bricks == 0 {
            return Err(BlocksError::EmptyDomain);
        }

        let total_voxels = active_bricks * BRICK_VOL;
        let mut phi = Vec::with_capacity(total_voxels);
        let mut vol_frac = Vec::with_capacity(total_voxels);
        let mut surf_area = Vec::with_capacity(total_voxels);
        let mut surf_normal_oct = Vec::with_capacity(total_voxels);
        let mut flags_region = Vec::with_capacity(total_voxels);

        for res in &active_results {
            phi.extend_from_slice(&res.phi);
            vol_frac.extend_from_slice(&res.vol_frac);
            surf_area.extend_from_slice(&res.surf_area);
            surf_normal_oct.extend_from_slice(&res.surf_normal_oct);
            flags_region.extend_from_slice(&res.flags_region);
        }
        let material_id = vec![0u16; total_voxels];
        let brick_adj = build_adjacency(&brick_coords, &coarse_dir, brick_dims);

        let stats = GridStats {
            brick_dims,
            total_brick_slots: total_slots,
            active_bricks,
            interior_solid_voxels,
            cut_boundary_voxels,
            interior_fluid_voxels,
            bricks_culled_by_interval,
            bricks_fast_filled_interior,
            min_wall_voxels: None,
            thin_wall_region_ids: Vec::new(),
        };

        let mut grid = Self {
            origin,
            voxel_size,
            brick_dims,
            mode,
            geometry_hash: source.content_hash(),
            coarse_dir,
            brick_coords,
            brick_adj,
            phi,
            vol_frac,
            surf_area,
            surf_normal_oct,
            flags_region,
            material_id,
            regions: source.feature_regions().to_vec(),
            stats,
        };
        grid.refresh_wall_thickness(source);
        Ok(grid)
    }

    /// Re-sample wall thickness against `source` and store it in `stats` so every solver's
    /// `ConfidenceReport` can report it without needing the geometry source.
    pub fn refresh_wall_thickness(&mut self, source: &dyn GeometrySource) {
        match self.estimate_wall_thickness(source) {
            Some(est) => {
                self.stats.min_wall_voxels = Some(est.p5_voxels);
                self.stats.thin_wall_region_ids = est.thin_region_ids;
            }
            None => {
                self.stats.min_wall_voxels = None;
                self.stats.thin_wall_region_ids.clear();
            }
        }
    }

    /// Index of the voxel slot containing world point `p`, or `None` when `p` lies outside the
    /// grid box or in a brick that was never allocated.
    pub fn voxel_index_at(&self, p: [f32; 3]) -> Option<usize> {
        let h = self.voxel_size;
        let mut g = [0usize; 3];
        for a in 0..3 {
            let c = ((p[a] - self.origin[a]) / h).floor();
            if !c.is_finite() || c < 0.0 {
                return None;
            }
            g[a] = c as usize;
        }
        let nb = [
            self.brick_dims[0] as usize,
            self.brick_dims[1] as usize,
            self.brick_dims[2] as usize,
        ];
        let b = [g[0] / BRICK_DIM, g[1] / BRICK_DIM, g[2] / BRICK_DIM];
        if b[0] >= nb[0] || b[1] >= nb[1] || b[2] >= nb[2] {
            return None;
        }
        let b_id = *self.coarse_dir.get(b[0] + nb[0] * (b[1] + nb[1] * b[2]))?;
        if b_id == EMPTY_BRICK {
            return None;
        }
        let l = [g[0] % BRICK_DIM, g[1] % BRICK_DIM, g[2] % BRICK_DIM];
        Some(b_id as usize * BRICK_VOL + l[0] + BRICK_DIM * (l[1] + BRICK_DIM * l[2]))
    }

    /// Heap bytes held by this grid (used for session cache accounting).
    pub fn heap_bytes(&self) -> usize {
        use std::mem::size_of;
        self.coarse_dir.capacity() * size_of::<u32>()
            + self.brick_coords.capacity() * size_of::<[u32; 3]>()
            + self.brick_adj.capacity() * size_of::<[u32; 27]>()
            + self.phi.capacity() * size_of::<f32>()
            + self.vol_frac.capacity() * size_of::<f32>()
            + self.surf_area.capacity() * size_of::<f32>()
            + self.surf_normal_oct.capacity() * size_of::<u32>()
            + self.flags_region.capacity() * size_of::<u32>()
            + self.material_id.capacity() * size_of::<u16>()
    }

    /// `GeometryResolutionReport` for this grid, including the measured minimum wall thickness
    /// and the names of regions with walls thinner than two voxels.
    pub fn resolution_report(&self, active_voxels: usize) -> GeometryResolutionReport {
        let underresolved_regions = self
            .stats
            .thin_wall_region_ids
            .iter()
            .map(|&rid| {
                self.regions
                    .iter()
                    .find(|r| r.id == rid)
                    .map(|r| r.name.clone())
                    .unwrap_or_else(|| "untagged_surface".to_string())
            })
            .collect();
        GeometryResolutionReport {
            voxel_size_m: self.voxel_size,
            active_bricks: self.num_bricks(),
            active_voxels,
            cut_voxels: self.stats.cut_boundary_voxels,
            min_wall_voxels: self.stats.min_wall_voxels,
            underresolved_regions,
        }
    }

    #[inline]
    pub fn num_bricks(&self) -> usize {
        self.brick_coords.len()
    }

    #[inline]
    pub fn total_voxel_slots(&self) -> usize {
        self.brick_coords.len() * BRICK_VOL
    }

    /// World-space center of local voxel `(lx, ly, lz)` inside `brick_id`.
    #[inline]
    pub fn voxel_center(&self, brick_id: usize, lx: usize, ly: usize, lz: usize) -> [f32; 3] {
        let [bx, by, bz] = self.brick_coords[brick_id];
        let gx = (bx as usize * BRICK_DIM + lx) as f32 + 0.5;
        let gy = (by as usize * BRICK_DIM + ly) as f32 + 0.5;
        let gz = (bz as usize * BRICK_DIM + lz) as f32 + 0.5;
        [
            self.origin[0] + gx * self.voxel_size,
            self.origin[1] + gy * self.voxel_size,
            self.origin[2] + gz * self.voxel_size,
        ]
    }

    /// Lookup dense `brick_id` from coarse brick coordinates.
    #[inline]
    pub fn brick_at(&self, bx: u32, by: u32, bz: u32) -> u32 {
        if bx >= self.brick_dims[0] || by >= self.brick_dims[1] || bz >= self.brick_dims[2] {
            return EMPTY_BRICK;
        }
        self.coarse_dir[coarse_slot([bx, by, bz], self.brick_dims)]
    }

    /// Exact integrated solid volume [m³] using sub-voxel SDF volume fractions.
    pub fn total_solid_volume(&self) -> f64 {
        let dv = (self.voxel_size as f64).powi(3);
        let sum: f64 = self.vol_frac.par_iter().map(|&v| v as f64).sum();
        sum * dv
    }

    /// Exact integrated boundary surface area [m²] using analytical cube-plane cut areas
    /// (eliminating the ~1.5× staircasing area bias!).
    pub fn total_surface_area(&self) -> f64 {
        self.surf_area.par_iter().map(|&a| a as f64).sum()
    }

    /// Surface area [m²] belonging to a specific named `region_id` (e.g., Sprint `EntityRef` or Clay feature).
    pub fn region_surface_area(&self, region_id: u16) -> f64 {
        self.surf_area
            .par_iter()
            .zip(self.flags_region.par_iter())
            .filter_map(|(&a, &fr)| {
                if unpack_region_id(fr) == region_id {
                    Some(a as f64)
                } else {
                    None
                }
            })
            .sum()
    }

    /// Fast thin-wall thickness estimate (in voxels) for `ConfidenceReport::min_wall_voxels`.
    /// Samples cut-boundary voxels and walks inward along `-normal` to find local wall thickness.
    pub fn estimate_min_wall_voxels(&self, source: &dyn GeometrySource) -> Option<f32> {
        self.estimate_wall_thickness(source).map(|e| e.p5_voxels)
    }

    /// Wall-thickness survey: 5th-percentile thickness plus the regions that own sub-2-voxel walls.
    pub fn estimate_wall_thickness(
        &self,
        source: &dyn GeometrySource,
    ) -> Option<WallThicknessEstimate> {
        let h = self.voxel_size;
        // A surface mesh is measured exactly and region by region, so a small thin rib counts.
        if let Some(thinnest) = source.section_survey().map(|s| s.regions)
            && let Some(first) = thinnest.first()
        {
            let limit = (MIN_RESOLVED_WALL_VOXELS
                - blocks_core::confidence::WALL_VOXELS_MEASUREMENT_SLACK)
                as f64
                * h as f64;
            return Some(WallThicknessEstimate {
                p5_voxels: (first.thickness_m / h as f64) as f32,
                thin_region_ids: thinnest
                    .iter()
                    .take_while(|r| r.thickness_m < limit)
                    .map(|r| r.region_id)
                    .collect(),
            });
        }
        let mut cut_samples: Vec<([f32; 3], [f32; 3], u16)> = Vec::new();
        for b in 0..self.num_bricks() {
            let base = b * BRICK_VOL;
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let idx = base + local_index(lx, ly, lz);
                        if unpack_cell_class(self.flags_region[idx]) == CELL_CUT_BOUNDARY {
                            let c = self.voxel_center(b, lx, ly, lz);
                            let n = unpack_oct_normal(self.surf_normal_oct[idx]);
                            // Project onto the exact zero-isosurface: p0 = c - phi * n
                            let p0 = [
                                c[0] - self.phi[idx] * n[0],
                                c[1] - self.phi[idx] * n[1],
                                c[2] - self.phi[idx] * n[2],
                            ];
                            cut_samples.push((p0, n, unpack_region_id(self.flags_region[idx])));
                        }
                    }
                }
            }
        }
        if cut_samples.is_empty() {
            return None;
        }
        // Subsample up to 256 boundary points evenly so this check stays < 1 ms.
        let stride = (cut_samples.len() / 256).max(1);
        let probes: Vec<([f32; 3], [f32; 3], u16)> =
            cut_samples.into_iter().step_by(stride).collect();

        // Check thickness along inward ray at distances 0.5h, 1.0h, 1.5h, ..., 8.0h.
        let steps: [f32; 16] = std::array::from_fn(|k| (k as f32 + 1.0) * 0.5);
        let mut pts = Vec::with_capacity(probes.len() * steps.len());
        for &(p0, n, _) in &probes {
            for &s in &steps {
                let d = s * h;
                pts.push([p0[0] - d * n[0], p0[1] - d * n[1], p0[2] - d * n[2]]);
            }
        }
        let mut phis = vec![0.0f32; pts.len()];
        source.eval_sdf_batch(&pts, &mut phis);

        let thin_limit =
            MIN_RESOLVED_WALL_VOXELS - blocks_core::confidence::WALL_VOXELS_MEASUREMENT_SLACK;
        let mut thicknesses: Vec<f32> = Vec::with_capacity(probes.len());
        let mut thin_region_ids: Vec<u16> = Vec::new();
        for (i, probe) in probes.iter().enumerate() {
            let row = &phis[i * steps.len()..(i + 1) * steps.len()];
            // A non-finite SDF sample cannot be interpreted as "inside"; skip the ray.
            if row.iter().any(|v| !v.is_finite()) {
                continue;
            }
            // Ignore rays that immediately graze outside (corner grazing)
            if row[0] > 0.05 * h {
                continue;
            }
            let mut exited_at = None;
            for (k, &v) in row.iter().enumerate().skip(1) {
                if v > 0.0 {
                    // Linear interpolation between step k-1 (inside) and step k (outside)
                    let prev = row[k - 1];
                    let frac = (-prev) / (v - prev).max(1e-12);
                    exited_at = Some(steps[k - 1] + frac * 0.5);
                    break;
                }
            }
            let t = exited_at.unwrap_or(8.0);
            if t < thin_limit {
                thin_region_ids.push(probe.2);
            }
            thicknesses.push(t);
        }
        if thicknesses.is_empty() {
            return None;
        }
        thicknesses.sort_by(|a, b| a.total_cmp(b));
        // Report 5th percentile so a single sharp chamfer edge doesn't dominate the part metric.
        let p5_idx = (thicknesses.len() as f32 * 0.05) as usize;
        let p5_voxels = thicknesses[p5_idx.min(thicknesses.len() - 1)];
        thin_region_ids.sort_unstable();
        thin_region_ids.dedup();
        if p5_voxels >= thin_limit {
            // Fewer than 5% of samples are thin (sharp edges / chamfers): not a thin-wall part.
            thin_region_ids.clear();
        }
        Some(WallThicknessEstimate {
            p5_voxels,
            thin_region_ids,
        })
    }

    /// Incrementally re-evaluates only active bricks intersecting `dirty_aabb`, preserving
    /// every unchanged `brick_id` in place so GPU warm-start buffers remain hot!
    ///
    /// If the modified region requires newly allocated bricks outside the current active set,
    /// performs a full rebuild and sets `rebuilt_topology = true`.
    pub fn update_dirty_bricks(
        &mut self,
        source: &dyn GeometrySource,
        dirty_aabb: Aabb,
    ) -> Result<DirtyUpdateReport> {
        let brick_edge = self.voxel_size * BRICK_DIM as f32;
        let cut_margin = 0.87 * self.voxel_size;
        let padded = dirty_aabb.padded(cut_margin);

        // Check if any currently-empty brick inside `padded` would now become active.
        let [nx, ny, nz] = self.brick_dims;
        let min_b = [
            (((padded.min[0] - self.origin[0]) / brick_edge).floor() as i32).clamp(0, nx as i32 - 1)
                as u32,
            (((padded.min[1] - self.origin[1]) / brick_edge).floor() as i32).clamp(0, ny as i32 - 1)
                as u32,
            (((padded.min[2] - self.origin[2]) / brick_edge).floor() as i32).clamp(0, nz as i32 - 1)
                as u32,
        ];
        let max_b = [
            (((padded.max[0] - self.origin[0]) / brick_edge).floor() as i32).clamp(0, nx as i32 - 1)
                as u32,
            (((padded.max[1] - self.origin[1]) / brick_edge).floor() as i32).clamp(0, ny as i32 - 1)
                as u32,
            (((padded.max[2] - self.origin[2]) / brick_edge).floor() as i32).clamp(0, nz as i32 - 1)
                as u32,
        ];

        let mut dirty_brick_ids = Vec::new();
        for bz in min_b[2]..=max_b[2] {
            for by in min_b[1]..=max_b[1] {
                for bx in min_b[0]..=max_b[0] {
                    let bid = self.brick_at(bx, by, bz);
                    if bid == EMPTY_BRICK {
                        let aabb = brick_world_aabb(self.origin, brick_edge, [bx, by, bz]);
                        if !matches!(
                            source.classify_aabb(aabb, cut_margin),
                            IntervalClass::CompletelyOutside
                        ) {
                            // Topology expanded: rebuild cleanly.
                            *self = Self::build(source, self.voxel_size, self.mode)?;
                            return Ok(DirtyUpdateReport {
                                dirty_brick_ids: (0..self.num_bricks() as u32).collect(),
                                unchanged_bricks: 0,
                                rebuilt_topology: true,
                            });
                        }
                    } else {
                        dirty_brick_ids.push(bid);
                    }
                }
            }
        }

        let mode = self.mode;
        let origin = self.origin;
        let voxel_size = self.voxel_size;
        let updated: Vec<(u32, BrickEvalResult)> = dirty_brick_ids
            .par_iter()
            .map(|&bid| {
                let coord = self.brick_coords[bid as usize];
                let aabb = brick_world_aabb(origin, brick_edge, coord);
                let class = source.classify_aabb(aabb, cut_margin);
                (
                    bid,
                    eval_single_brick(source, origin, voxel_size, coord, class, mode),
                )
            })
            .collect();
        ensure_evaluated(source, updated.iter().map(|(_, r)| r))?;

        for (bid, res) in updated {
            let base = bid as usize * BRICK_VOL;
            self.phi[base..base + BRICK_VOL].copy_from_slice(&res.phi);
            self.vol_frac[base..base + BRICK_VOL].copy_from_slice(&res.vol_frac);
            self.surf_area[base..base + BRICK_VOL].copy_from_slice(&res.surf_area);
            self.surf_normal_oct[base..base + BRICK_VOL].copy_from_slice(&res.surf_normal_oct);
            self.flags_region[base..base + BRICK_VOL].copy_from_slice(&res.flags_region);
        }

        self.geometry_hash = source.content_hash();
        self.refresh_wall_thickness(source);
        let unchanged_bricks = self.num_bricks().saturating_sub(dirty_brick_ids.len());
        Ok(DirtyUpdateReport {
            dirty_brick_ids,
            unchanged_bricks,
            rebuilt_topology: false,
        })
    }
}

/// A failed or NaN SDF evaluation is an error (N-14): the brick buffers would otherwise hold
/// zeros or NaN that read as solid material.
fn ensure_evaluated<'a>(
    source: &dyn GeometrySource,
    bricks: impl Iterator<Item = &'a BrickEvalResult>,
) -> Result<()> {
    if let Some(e) = source.evaluation_error() {
        return Err(BlocksError::InvalidGeometry(format!(
            "the geometry could not be evaluated: {e}"
        )));
    }
    for b in bricks {
        if b.phi.iter().any(|v| v.is_nan()) {
            return Err(BlocksError::InvalidGeometry(format!(
                "the signed distance field is NaN inside brick {:?}; the geometry is not defined there",
                b.coord
            )));
        }
    }
    Ok(())
}

#[inline]
fn coarse_slot(coord: [u32; 3], dims: [u32; 3]) -> usize {
    coord[0] as usize
        + dims[0] as usize * (coord[1] as usize + dims[1] as usize * coord[2] as usize)
}

#[inline]
fn brick_world_aabb(origin: [f32; 3], brick_edge: f32, coord: [u32; 3]) -> Aabb {
    let min = [
        origin[0] + coord[0] as f32 * brick_edge,
        origin[1] + coord[1] as f32 * brick_edge,
        origin[2] + coord[2] as f32 * brick_edge,
    ];
    Aabb::new(
        min,
        [
            min[0] + brick_edge,
            min[1] + brick_edge,
            min[2] + brick_edge,
        ],
    )
}

fn build_adjacency(
    brick_coords: &[[u32; 3]],
    coarse_dir: &[u32],
    dims: [u32; 3],
) -> Vec<[u32; 27]> {
    let [nx, ny, nz] = [dims[0] as i32, dims[1] as i32, dims[2] as i32];
    brick_coords
        .par_iter()
        .map(|&[bx, by, bz]| {
            let mut adj = [EMPTY_BRICK; 27];
            let mut idx = 0;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let cx = bx as i32 + dx;
                        let cy = by as i32 + dy;
                        let cz = bz as i32 + dz;
                        if cx >= 0 && cx < nx && cy >= 0 && cy < ny && cz >= 0 && cz < nz {
                            adj[idx] =
                                coarse_dir[coarse_slot([cx as u32, cy as u32, cz as u32], dims)];
                        }
                        idx += 1;
                    }
                }
            }
            adj
        })
        .collect()
}

fn eval_single_brick(
    source: &dyn GeometrySource,
    origin: [f32; 3],
    voxel_size: f32,
    coord: [u32; 3],
    class: IntervalClass,
    mode: DomainMode,
) -> BrickEvalResult {
    match class {
        IntervalClass::CompletelyInside => BrickEvalResult {
            coord,
            has_active: true,
            fast_interior: true,
            interior_solid: BRICK_VOL,
            cut_boundary: 0,
            interior_fluid: 0,
            phi: [-voxel_size * 2.0; BRICK_VOL],
            vol_frac: [1.0; BRICK_VOL],
            surf_area: [0.0; BRICK_VOL],
            surf_normal_oct: [0; BRICK_VOL],
            flags_region: [pack_flags_region(0, CELL_INTERIOR_SOLID, 0); BRICK_VOL],
        },
        IntervalClass::CompletelyOutside => {
            let fluid_mode = matches!(mode, DomainMode::SolidAndFluid { .. });
            let cell_class = if fluid_mode {
                CELL_INTERIOR_FLUID
            } else {
                CELL_VOID
            };
            BrickEvalResult {
                coord,
                has_active: fluid_mode,
                fast_interior: false,
                interior_solid: 0,
                cut_boundary: 0,
                interior_fluid: if fluid_mode { BRICK_VOL } else { 0 },
                phi: [voxel_size * 2.0; BRICK_VOL],
                vol_frac: [0.0; BRICK_VOL],
                surf_area: [0.0; BRICK_VOL],
                surf_normal_oct: [0; BRICK_VOL],
                flags_region: [pack_flags_region(0, cell_class, 0); BRICK_VOL],
            }
        }
        IntervalClass::Intersecting => {
            let mut pts = [[0.0f32; 3]; BRICK_VOL];
            let base_x = origin[0] + (coord[0] as usize * BRICK_DIM) as f32 * voxel_size;
            let base_y = origin[1] + (coord[1] as usize * BRICK_DIM) as f32 * voxel_size;
            let base_z = origin[2] + (coord[2] as usize * BRICK_DIM) as f32 * voxel_size;
            for lz in 0..BRICK_DIM {
                let z = base_z + (lz as f32 + 0.5) * voxel_size;
                for ly in 0..BRICK_DIM {
                    let y = base_y + (ly as f32 + 0.5) * voxel_size;
                    for lx in 0..BRICK_DIM {
                        let x = base_x + (lx as f32 + 0.5) * voxel_size;
                        pts[local_index(lx, ly, lz)] = [x, y, z];
                    }
                }
            }

            let mut phi = [0.0f32; BRICK_VOL];
            let mut normals = [[0.0f32; 3]; BRICK_VOL];
            source.eval_sdf_and_normal_batch(&pts, 0.25 * voxel_size, &mut phi, &mut normals);

            let mut vol_frac = [0.0f32; BRICK_VOL];
            let mut surf_area = [0.0f32; BRICK_VOL];
            let mut surf_normal_oct = [0u32; BRICK_VOL];
            let mut flags_region = [0u32; BRICK_VOL];

            let mut cut_indices = Vec::new();
            let mut cut_points = Vec::new();
            let mut cut_normals = Vec::new();

            let h2 = voxel_size * voxel_size;
            let inv_h = 1.0 / voxel_size;
            let fluid_mode = matches!(mode, DomainMode::SolidAndFluid { .. });

            let mut interior_solid = 0usize;
            let mut cut_boundary = 0usize;
            let mut interior_fluid = 0usize;

            for i in 0..BRICK_VOL {
                let d_norm = phi[i] * inv_h;
                let (v, a_unit) = cube_plane_vol_area(normals[i], d_norm);
                vol_frac[i] = v;
                surf_area[i] = a_unit * h2;
                surf_normal_oct[i] = pack_oct_normal(normals[i]);

                if a_unit > 1e-6 || (v > 0.0 && v < 1.0) {
                    cut_boundary += 1;
                    flags_region[i] = pack_flags_region(0, CELL_CUT_BOUNDARY, 0);
                    cut_indices.push(i);
                    cut_points.push(pts[i]);
                    cut_normals.push(normals[i]);
                } else if v >= 1.0 {
                    interior_solid += 1;
                    flags_region[i] = pack_flags_region(0, CELL_INTERIOR_SOLID, 0);
                } else if fluid_mode {
                    interior_fluid += 1;
                    flags_region[i] = pack_flags_region(0, CELL_INTERIOR_FLUID, 0);
                } else {
                    flags_region[i] = pack_flags_region(0, CELL_VOID, 0);
                }
            }

            if !cut_indices.is_empty() {
                let mut tags = vec![0u16; cut_indices.len()];
                source.tag_boundary_voxels(&cut_points, &cut_normals, voxel_size, &mut tags);
                for (&voxel_idx, &tag) in cut_indices.iter().zip(tags.iter()) {
                    flags_region[voxel_idx] = pack_flags_region(tag, CELL_CUT_BOUNDARY, 0);
                }
            }

            let has_active = match mode {
                DomainMode::SolidOnly => interior_solid + cut_boundary > 0,
                DomainMode::SolidAndFluid { .. } => true,
            };

            BrickEvalResult {
                coord,
                has_active,
                fast_interior: false,
                interior_solid,
                cut_boundary,
                interior_fluid,
                phi,
                vol_frac,
                surf_area,
                surf_normal_oct,
                flags_region,
            }
        }
    }
}

#[cfg(test)]
mod evaluation_error_tests {
    use super::*;
    use blocks_geometry::SphereSdf;

    /// A sphere whose evaluation can be made to fail, return NaN, or fail validation.
    struct Faulty {
        inner: SphereSdf,
        nan: bool,
        eval_error: bool,
        invalid: bool,
    }

    impl GeometrySource for Faulty {
        fn bounds(&self) -> Aabb {
            self.inner.bounds()
        }
        fn content_hash(&self) -> u64 {
            1
        }
        fn classify_aabb(&self, _aabb: Aabb, _margin: f32) -> IntervalClass {
            IntervalClass::Intersecting
        }
        fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
            self.inner.eval_sdf_batch(points, out_phi);
            if self.nan {
                out_phi.fill(f32::NAN);
            }
        }
        fn validate(&self) -> Result<()> {
            if self.invalid {
                Err(BlocksError::UnboundedSdf("test source".into()))
            } else {
                Ok(())
            }
        }
        fn evaluation_error(&self) -> Option<String> {
            self.eval_error.then(|| "jit failed".to_string())
        }
        fn feature_regions(&self) -> &[FeatureRegion] {
            &[]
        }
        fn tag_boundary_voxels(&self, _: &[[f32; 3]], _: &[[f32; 3]], _: f32, out: &mut [u16]) {
            out.fill(0);
        }
    }

    fn faulty(nan: bool, eval_error: bool, invalid: bool) -> Faulty {
        Faulty {
            inner: SphereSdf::new([0.0, 0.0, 0.0], 0.01),
            nan,
            eval_error,
            invalid,
        }
    }

    #[test]
    fn evaluation_failures_nan_fields_and_invalid_sources_fail_the_grid_build() {
        BrickGrid::build(&faulty(false, false, false), 0.002, DomainMode::SolidOnly).unwrap();

        let e = BrickGrid::build(&faulty(false, true, false), 0.002, DomainMode::SolidOnly)
            .unwrap_err();
        assert_eq!(e.code(), "invalid_geometry");
        assert!(e.to_string().contains("jit failed"), "{e}");

        let e = BrickGrid::build(&faulty(true, false, false), 0.002, DomainMode::SolidOnly)
            .unwrap_err();
        assert_eq!(e.code(), "invalid_geometry");
        assert!(e.to_string().contains("NaN"), "{e}");

        let e = BrickGrid::build(&faulty(false, false, true), 0.002, DomainMode::SolidOnly)
            .unwrap_err();
        assert_eq!(e.code(), "unbounded_sdf");

        // The incremental path is guarded too.
        let mut grid =
            BrickGrid::build(&faulty(false, false, false), 0.002, DomainMode::SolidOnly).unwrap();
        let dirty = Aabb::new([-0.002, -0.002, -0.002], [0.002, 0.002, 0.002]);
        let e = grid
            .update_dirty_bricks(&faulty(true, false, false), dirty)
            .unwrap_err();
        assert_eq!(e.code(), "invalid_geometry");
    }
}
