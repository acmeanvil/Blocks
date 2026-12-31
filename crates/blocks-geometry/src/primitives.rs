//! Exact analytical SDF primitives for ultra-fast unit tests and closed-form benchmarks.

use blocks_core::math::{len3, normalize3, sub3};
use blocks_core::{Aabb, FeatureRegion};

use crate::{GeometrySource, IntervalClass, fnv1a_hash};

/// Exact sphere SDF centered at `center` with radius `radius` [m].
pub struct SphereSdf {
    pub center: [f32; 3],
    pub radius: f32,
    regions: Vec<FeatureRegion>,
}

impl SphereSdf {
    pub fn new(center: [f32; 3], radius: f32) -> Self {
        Self {
            center,
            radius,
            regions: vec![FeatureRegion {
                id: 1,
                name: "sphere_surface".into(),
                entity_ref: None,
            }],
        }
    }

    pub fn analytical_volume(&self) -> f64 {
        let r = self.radius as f64;
        (4.0 / 3.0) * std::f64::consts::PI * r * r * r
    }

    pub fn analytical_area(&self) -> f64 {
        let r = self.radius as f64;
        4.0 * std::f64::consts::PI * r * r
    }
}

impl GeometrySource for SphereSdf {
    fn bounds(&self) -> Aabb {
        Aabb::new(
            [
                self.center[0] - self.radius,
                self.center[1] - self.radius,
                self.center[2] - self.radius,
            ],
            [
                self.center[0] + self.radius,
                self.center[1] + self.radius,
                self.center[2] + self.radius,
            ],
        )
    }

    fn content_hash(&self) -> u64 {
        fnv1a_hash(format!("sphere:{:?}:{}", self.center, self.radius).as_bytes())
    }

    fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
        let d_min = aabb.distance_sq_to_point(self.center).sqrt();
        if d_min > self.radius + margin {
            return IntervalClass::CompletelyOutside;
        }
        // Farthest corner distance
        let mut d_max_sq = 0.0f32;
        for i in 0..3 {
            let a = (aabb.min[i] - self.center[i]).abs();
            let b = (aabb.max[i] - self.center[i]).abs();
            let m = a.max(b);
            d_max_sq += m * m;
        }
        if d_max_sq.sqrt() < self.radius - margin {
            IntervalClass::CompletelyInside
        } else {
            IntervalClass::Intersecting
        }
    }

    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        for (i, &p) in points.iter().enumerate() {
            out_phi[i] = len3(sub3(p, self.center)) - self.radius;
        }
    }

    fn eval_sdf_and_normal_batch(
        &self,
        points: &[[f32; 3]],
        _eps: f32,
        out_phi: &mut [f32],
        out_normals: &mut [[f32; 3]],
    ) {
        for (i, &p) in points.iter().enumerate() {
            let d = sub3(p, self.center);
            let r = len3(d);
            out_phi[i] = r - self.radius;
            out_normals[i] = normalize3(d);
        }
    }

    fn feature_regions(&self) -> &[FeatureRegion] {
        &self.regions
    }

    fn tag_boundary_voxels(
        &self,
        _points: &[[f32; 3]],
        _normals: &[[f32; 3]],
        _voxel_size: f32,
        out_tags: &mut [u16],
    ) {
        out_tags.fill(1);
    }
}

/// Exact axis-aligned box SDF with 6 named faces (`x_min..z_max`).
pub struct BoxSdf {
    pub min: [f32; 3],
    pub max: [f32; 3],
    regions: Vec<FeatureRegion>,
}

impl BoxSdf {
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self {
            min,
            max,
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
                    name: "y_min".into(),
                    entity_ref: Some("b1:F03".into()),
                },
                FeatureRegion {
                    id: 4,
                    name: "y_max".into(),
                    entity_ref: Some("b1:F04".into()),
                },
                FeatureRegion {
                    id: 5,
                    name: "z_min".into(),
                    entity_ref: Some("b1:F05".into()),
                },
                FeatureRegion {
                    id: 6,
                    name: "z_max".into(),
                    entity_ref: Some("b1:F06".into()),
                },
            ],
        }
    }

    pub fn analytical_volume(&self) -> f64 {
        let s = self.bounds().size();
        s[0] as f64 * s[1] as f64 * s[2] as f64
    }

    pub fn analytical_area(&self) -> f64 {
        let s = self.bounds().size();
        2.0 * (s[0] as f64 * s[1] as f64 + s[1] as f64 * s[2] as f64 + s[2] as f64 * s[0] as f64)
    }

    #[inline]
    fn eval_point(&self, p: [f32; 3]) -> f32 {
        let c = self.bounds().center();
        let h = [
            0.5 * (self.max[0] - self.min[0]),
            0.5 * (self.max[1] - self.min[1]),
            0.5 * (self.max[2] - self.min[2]),
        ];
        let q = [
            (p[0] - c[0]).abs() - h[0],
            (p[1] - c[1]).abs() - h[1],
            (p[2] - c[2]).abs() - h[2],
        ];
        let out_d = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt();
        let in_d = q[0].max(q[1]).max(q[2]).min(0.0);
        out_d + in_d
    }
}

impl GeometrySource for BoxSdf {
    fn bounds(&self) -> Aabb {
        Aabb::new(self.min, self.max)
    }

    fn content_hash(&self) -> u64 {
        fnv1a_hash(format!("box:{:?}:{:?}", self.min, self.max).as_bytes())
    }

    fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
        if !aabb.padded(margin).intersects(&self.bounds()) {
            return IntervalClass::CompletelyOutside;
        }
        let inner = Aabb::new(
            [
                self.min[0] + margin,
                self.min[1] + margin,
                self.min[2] + margin,
            ],
            [
                self.max[0] - margin,
                self.max[1] - margin,
                self.max[2] - margin,
            ],
        );
        if !inner.is_empty()
            && aabb.min[0] >= inner.min[0]
            && aabb.max[0] <= inner.max[0]
            && aabb.min[1] >= inner.min[1]
            && aabb.max[1] <= inner.max[1]
            && aabb.min[2] >= inner.min[2]
            && aabb.max[2] <= inner.max[2]
        {
            IntervalClass::CompletelyInside
        } else {
            IntervalClass::Intersecting
        }
    }

    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        for (i, &p) in points.iter().enumerate() {
            out_phi[i] = self.eval_point(p);
        }
    }

    fn feature_regions(&self) -> &[FeatureRegion] {
        &self.regions
    }

    fn tag_boundary_voxels(
        &self,
        points: &[[f32; 3]],
        _normals: &[[f32; 3]],
        _voxel_size: f32,
        out_tags: &mut [u16],
    ) {
        for (i, &p) in points.iter().enumerate() {
            let d = [
                (p[0] - self.min[0]).abs(),
                (self.max[0] - p[0]).abs(),
                (p[1] - self.min[1]).abs(),
                (self.max[1] - p[1]).abs(),
                (p[2] - self.min[2]).abs(),
                (self.max[2] - p[2]).abs(),
            ];
            let mut best = 0usize;
            for j in 1..6 {
                if d[j] < d[best] {
                    best = j;
                }
            }
            out_tags[i] = (best + 1) as u16;
        }
    }
}

/// Finite Z-axis cylinder SDF centered at `(cx, cy)` spanning `[z_min, z_max]`.
pub struct CylinderSdf {
    pub center_xy: [f32; 2],
    pub radius: f32,
    pub z_min: f32,
    pub z_max: f32,
    regions: Vec<FeatureRegion>,
}

impl CylinderSdf {
    pub fn new(center_xy: [f32; 2], radius: f32, z_min: f32, z_max: f32) -> Self {
        Self {
            center_xy,
            radius,
            z_min,
            z_max,
            regions: vec![
                FeatureRegion {
                    id: 1,
                    name: "cyl_wall".into(),
                    entity_ref: None,
                },
                FeatureRegion {
                    id: 2,
                    name: "z_min".into(),
                    entity_ref: None,
                },
                FeatureRegion {
                    id: 3,
                    name: "z_max".into(),
                    entity_ref: None,
                },
            ],
        }
    }

    pub fn analytical_volume(&self) -> f64 {
        let r = self.radius as f64;
        let h = (self.z_max - self.z_min) as f64;
        std::f64::consts::PI * r * r * h
    }

    pub fn analytical_area(&self) -> f64 {
        let r = self.radius as f64;
        let h = (self.z_max - self.z_min) as f64;
        2.0 * std::f64::consts::PI * r * (r + h)
    }
}

impl GeometrySource for CylinderSdf {
    fn bounds(&self) -> Aabb {
        Aabb::new(
            [
                self.center_xy[0] - self.radius,
                self.center_xy[1] - self.radius,
                self.z_min,
            ],
            [
                self.center_xy[0] + self.radius,
                self.center_xy[1] + self.radius,
                self.z_max,
            ],
        )
    }

    fn content_hash(&self) -> u64 {
        fnv1a_hash(
            format!(
                "cyl:{:?}:{}:{}:{}",
                self.center_xy, self.radius, self.z_min, self.z_max
            )
            .as_bytes(),
        )
    }

    fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
        if !aabb.padded(margin).intersects(&self.bounds()) {
            return IntervalClass::CompletelyOutside;
        }
        if aabb.min[2] >= self.z_min + margin && aabb.max[2] <= self.z_max - margin {
            let mut max_r2 = 0.0f32;
            for x in [aabb.min[0], aabb.max[0]] {
                for y in [aabb.min[1], aabb.max[1]] {
                    let dx = x - self.center_xy[0];
                    let dy = y - self.center_xy[1];
                    max_r2 = max_r2.max(dx * dx + dy * dy);
                }
            }
            if max_r2.sqrt() < self.radius - margin {
                return IntervalClass::CompletelyInside;
            }
        }
        IntervalClass::Intersecting
    }

    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        let zc = 0.5 * (self.z_min + self.z_max);
        let hz = 0.5 * (self.z_max - self.z_min);
        for (i, &p) in points.iter().enumerate() {
            let dr = ((p[0] - self.center_xy[0]).powi(2) + (p[1] - self.center_xy[1]).powi(2))
                .sqrt()
                - self.radius;
            let dz = (p[2] - zc).abs() - hz;
            let out_d = (dr.max(0.0).powi(2) + dz.max(0.0).powi(2)).sqrt();
            let in_d = dr.max(dz).min(0.0);
            out_phi[i] = out_d + in_d;
        }
    }

    fn feature_regions(&self) -> &[FeatureRegion] {
        &self.regions
    }

    fn tag_boundary_voxels(
        &self,
        points: &[[f32; 3]],
        _normals: &[[f32; 3]],
        _voxel_size: f32,
        out_tags: &mut [u16],
    ) {
        for (i, &p) in points.iter().enumerate() {
            let r =
                ((p[0] - self.center_xy[0]).powi(2) + (p[1] - self.center_xy[1]).powi(2)).sqrt();
            let d_wall = (r - self.radius).abs();
            let d_z0 = (p[2] - self.z_min).abs();
            let d_z1 = (p[2] - self.z_max).abs();
            out_tags[i] = if d_wall <= d_z0 && d_wall <= d_z1 {
                1
            } else if d_z0 <= d_z1 {
                2
            } else {
                3
            };
        }
    }
}

/// Analytical gyroid sheet inside a bounding box (cross-check counterpart to `FidgetSource::gyroid_in_box`).
pub struct GyroidBoxSdf {
    pub half_extent: [f32; 3],
    pub cell_size: f32,
    pub wall_thickness: f32,
}

impl GeometrySource for GyroidBoxSdf {
    fn bounds(&self) -> Aabb {
        Aabb::new(
            [
                -self.half_extent[0],
                -self.half_extent[1],
                -self.half_extent[2],
            ],
            self.half_extent,
        )
    }

    fn content_hash(&self) -> u64 {
        fnv1a_hash(
            format!(
                "gyroid_prim:{:?}:{}:{}",
                self.half_extent, self.cell_size, self.wall_thickness
            )
            .as_bytes(),
        )
    }

    fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
        if !aabb.padded(margin).intersects(&self.bounds()) {
            IntervalClass::CompletelyOutside
        } else {
            IntervalClass::Intersecting
        }
    }

    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        let k = std::f32::consts::TAU / self.cell_size;
        let inv_k = 1.0 / k;
        let half_t = 0.5 * self.wall_thickness;
        for (i, &p) in points.iter().enumerate() {
            let g = (k * p[0]).sin() * (k * p[1]).cos()
                + (k * p[1]).sin() * (k * p[2]).cos()
                + (k * p[2]).sin() * (k * p[0]).cos();
            let d_gyr = g.abs() * inv_k - half_t;
            let d_box = (p[0].abs() - self.half_extent[0])
                .max(p[1].abs() - self.half_extent[1])
                .max(p[2].abs() - self.half_extent[2]);
            out_phi[i] = d_gyr.max(d_box);
        }
    }

    fn feature_regions(&self) -> &[FeatureRegion] {
        &[]
    }

    fn tag_boundary_voxels(
        &self,
        _points: &[[f32; 3]],
        _normals: &[[f32; 3]],
        _voxel_size: f32,
        out_tags: &mut [u16],
    ) {
        out_tags.fill(0);
    }
}
