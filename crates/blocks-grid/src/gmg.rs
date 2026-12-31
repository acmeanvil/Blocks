//! 1:1 brick Geometric Multigrid (GMG) hierarchy built directly over `BrickGrid`.
//!
//! Coarsening levels inside active bricks require zero dynamic tree rebalancing:
//! - Level 0: `8³` voxels per brick (spacing `h`)
//! - Level 1: `4³` cells per brick (spacing `2h`)
//! - Level 2: `2³` cells per brick (spacing `4h`)
//! - Level 3: `1³` cell per brick (spacing `8h`)

use rayon::prelude::*;

use crate::brick::{BRICK_DIM, BrickGrid, local_index};

#[derive(Clone, Debug)]
pub struct CoarseBrickLevel {
    /// Cells per axis inside each brick (`4`, `2`, or `1`).
    pub brick_dim: usize,
    /// Voxel spacing at this coarse level (`2h`, `4h`, `8h`).
    pub spacing: f32,
    /// Volume-averaged solid volume fraction per coarse cell (`num_bricks * brick_dim^3`).
    pub vol_frac: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct GmgBrickHierarchy {
    pub level1_4x4x4: CoarseBrickLevel,
    pub level2_2x2x2: CoarseBrickLevel,
    pub level3_1x1x1: CoarseBrickLevel,
}

impl GmgBrickHierarchy {
    /// Build levels 1 (`4³`), 2 (`2³`), and 3 (`1³`) directly from a fine `BrickGrid`.
    pub fn build(grid: &BrickGrid) -> Self {
        let n_bricks = grid.num_bricks();
        let l1_vol = coarsen_bricks(&grid.vol_frac, n_bricks, BRICK_DIM);
        let l2_vol = coarsen_bricks(&l1_vol, n_bricks, 4);
        let l3_vol = coarsen_bricks(&l2_vol, n_bricks, 2);

        Self {
            level1_4x4x4: CoarseBrickLevel {
                brick_dim: 4,
                spacing: grid.voxel_size * 2.0,
                vol_frac: l1_vol,
            },
            level2_2x2x2: CoarseBrickLevel {
                brick_dim: 2,
                spacing: grid.voxel_size * 4.0,
                vol_frac: l2_vol,
            },
            level3_1x1x1: CoarseBrickLevel {
                brick_dim: 1,
                spacing: grid.voxel_size * 8.0,
                vol_frac: l3_vol,
            },
        }
    }

    /// Conservation check: coarse volume integral must match fine solid volume exactly.
    pub fn level_solid_volume(&self, level: usize) -> f64 {
        let lv = match level {
            1 => &self.level1_4x4x4,
            2 => &self.level2_2x2x2,
            _ => &self.level3_1x1x1,
        };
        let dv = (lv.spacing as f64).powi(3);
        let sum: f64 = lv.vol_frac.par_iter().map(|&v| v as f64).sum();
        sum * dv
    }
}

fn coarsen_bricks(fine: &[f32], n_bricks: usize, fine_dim: usize) -> Vec<f32> {
    let coarse_dim = fine_dim / 2;
    let fine_vol = fine_dim * fine_dim * fine_dim;
    let coarse_vol = coarse_dim * coarse_dim * coarse_dim;
    debug_assert_eq!(fine.len(), n_bricks * fine_vol);

    let mut out = vec![0.0f32; n_bricks * coarse_vol];
    out.par_chunks_mut(coarse_vol)
        .enumerate()
        .for_each(|(b, dst)| {
            let src = &fine[b * fine_vol..(b + 1) * fine_vol];
            for cz in 0..coarse_dim {
                for cy in 0..coarse_dim {
                    for cx in 0..coarse_dim {
                        let mut sum = 0.0f32;
                        for oz in 0..2 {
                            for oy in 0..2 {
                                for ox in 0..2 {
                                    let fx = cx * 2 + ox;
                                    let fy = cy * 2 + oy;
                                    let fz = cz * 2 + oz;
                                    let fi = if fine_dim == BRICK_DIM {
                                        local_index(fx, fy, fz)
                                    } else {
                                        fx + fine_dim * (fy + fine_dim * fz)
                                    };
                                    sum += src[fi];
                                }
                            }
                        }
                        dst[cx + coarse_dim * (cy + coarse_dim * cz)] = sum * 0.125;
                    }
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brick::DomainMode;
    use blocks_geometry::{FidgetSource, MeshSource, SphereSdf};

    #[test]
    fn sphere_volume_and_area_within_1_percent() {
        let sphere = SphereSdf::new([0.0, 0.0, 0.0], 0.05); // 50 mm radius
        let grid = BrickGrid::build(&sphere, 0.0025, DomainMode::SolidOnly).unwrap();
        let vol_err = (grid.total_solid_volume() - sphere.analytical_volume()).abs()
            / sphere.analytical_volume();
        let area_err =
            (grid.total_surface_area() - sphere.analytical_area()).abs() / sphere.analytical_area();
        assert!(vol_err < 0.01, "volume err {:.3}%", vol_err * 100.0);
        assert!(area_err < 0.01, "area err {:.3}%", area_err * 100.0);
        assert!(grid.stats.bricks_culled_by_interval > 0);
        assert!(grid.stats.bricks_fast_filled_interior > 0);

        // GMG hierarchy conserves volume identically across levels 1..3
        let gmg = GmgBrickHierarchy::build(&grid);
        for lv in 1..=3 {
            let lv_err = (gmg.level_solid_volume(lv) - grid.total_solid_volume()).abs()
                / grid.total_solid_volume();
            assert!(lv_err < 1e-5, "level {lv} volume mismatch {lv_err}");
        }
    }

    #[test]
    fn mesh_source_tagged_box_volume_area_and_face_tags() {
        let box_mesh = MeshSource::unit_box_tagged([0.0, 0.0, 0.0], [0.06, 0.04, 0.02]);
        let expected_v = 0.06 * 0.04 * 0.02;
        let expected_a = 2.0 * (0.06 * 0.04 + 0.04 * 0.02 + 0.02 * 0.06);

        // Coarse h = 2.5 mm (8 voxels across thickness): sharp 90-deg edges give O(h^2) ~1.3% rounding
        let coarse = BrickGrid::build(&box_mesh, 0.0025, DomainMode::SolidOnly).unwrap();
        let coarse_vol_err = (coarse.total_solid_volume() - expected_v).abs() / expected_v;
        let coarse_area_err = (coarse.total_surface_area() - expected_a).abs() / expected_a;
        assert!(
            coarse_vol_err < 0.02,
            "coarse vol err {:.3}%",
            coarse_vol_err * 100.0
        );
        assert!(
            coarse_area_err < 0.03,
            "coarse area err {:.3}%",
            coarse_area_err * 100.0
        );

        // Refined h = 1.25 mm (16 voxels across thickness): O(h^2) convergence drops both < 1%!
        let fine = BrickGrid::build(&box_mesh, 0.00125, DomainMode::SolidOnly).unwrap();
        let fine_vol_err = (fine.total_solid_volume() - expected_v).abs() / expected_v;
        let fine_area_err = (fine.total_surface_area() - expected_a).abs() / expected_a;
        assert!(
            fine_vol_err < 0.01,
            "fine mesh vol err {:.3}%",
            fine_vol_err * 100.0
        );
        assert!(
            fine_area_err < 0.01,
            "fine mesh area err {:.3}%",
            fine_area_err * 100.0
        );
        assert!(
            fine_vol_err < coarse_vol_err * 0.4,
            "expected O(h^2) convergence"
        );

        // Verify Sprint EntityRef face tags preserve individual face areas!
        let z_min_area = fine.region_surface_area(1); // 0.06 * 0.04 = 0.0024 m^2
        assert!(
            (z_min_area - 0.0024).abs() / 0.0024 < 0.04,
            "z_min region area={z_min_area}"
        );
    }

    #[test]
    fn fidget_gyroid_builds_with_interval_culling() {
        let gyroid = FidgetSource::gyroid_in_box([0.02, 0.02, 0.02], 0.02, 0.004);
        let grid = BrickGrid::build(&gyroid, 0.001, DomainMode::SolidOnly).unwrap();
        assert!(grid.total_solid_volume() > 0.0);
        assert!(grid.total_surface_area() > 0.0);
        assert!(grid.stats.cut_boundary_voxels > 0);
    }

    #[test]
    fn wall_thickness_is_stored_at_build_and_flags_only_sub_two_voxel_walls() {
        use blocks_geometry::BoxSdf;
        // 40 x 40 x 1 mm plate.
        let plate = BoxSdf::new([0.0, 0.0, 0.0], [0.04, 0.04, 0.001]);

        // h = 1 mm: the plate is ONE voxel thick => under-resolved, and the owning faces are named.
        let coarse = BrickGrid::build(&plate, 0.001, DomainMode::SolidOnly).unwrap();
        let w = coarse
            .stats
            .min_wall_voxels
            .expect("wall estimate stored at build");
        assert!((w - 1.0).abs() < 0.15, "expected ~1 voxel, got {w}");
        let rep = coarse.resolution_report(0);
        assert_eq!(rep.min_wall_voxels, Some(w));
        assert!(rep.thin_wall_underresolved());
        assert!(
            rep.underresolved_regions
                .iter()
                .any(|r| r == "z_min" || r == "z_max"),
            "thin regions: {:?}",
            rep.underresolved_regions
        );

        // h = 0.5 mm: exactly two voxels => resolved, must NOT be flagged by round-off.
        let two = BrickGrid::build(&plate, 0.0005, DomainMode::SolidOnly).unwrap();
        let w2 = two.stats.min_wall_voxels.unwrap();
        assert!((w2 - 2.0).abs() < 0.05, "expected ~2 voxels, got {w2}");
        assert!(!two.resolution_report(0).thin_wall_underresolved());
        assert!(two.resolution_report(0).underresolved_regions.is_empty());

        // h = 0.25 mm: four voxels.
        let four = BrickGrid::build(&plate, 0.00025, DomainMode::SolidOnly).unwrap();
        let w4 = four.stats.min_wall_voxels.unwrap();
        assert!((w4 - 4.0).abs() < 0.1, "expected ~4 voxels, got {w4}");
    }
}

#[cfg(test)]
mod locate_tests {
    use crate::{BRICK_VOL, BrickGrid, DomainMode};
    use blocks_geometry::BoxSdf;

    #[test]
    fn voxel_index_at_finds_containing_voxel_and_rejects_points_outside_the_grid() {
        let sdf = BoxSdf::new([0.0, 0.0, 0.0], [0.02, 0.02, 0.02]);
        let g = BrickGrid::build(&sdf, 0.002, DomainMode::SolidOnly).unwrap();
        let i = g.voxel_index_at([0.011, 0.011, 0.011]).unwrap();
        assert!(i < g.total_voxel_slots());
        assert!(g.vol_frac[i] >= 1.0, "centre of the box is interior solid");
        assert!(g.phi[i] < 0.0);
        assert_eq!(g.voxel_index_at([-1.0, 0.0, 0.0]), None);
        assert_eq!(g.voxel_index_at([1.0, 0.011, 0.011]), None);
        assert_eq!(g.voxel_index_at([f32::NAN, 0.0, 0.0]), None);
        // 22 bytes of field data per slot plus the per-brick tables.
        assert!(g.heap_bytes() >= g.num_bricks() * BRICK_VOL * 22);
    }
}
