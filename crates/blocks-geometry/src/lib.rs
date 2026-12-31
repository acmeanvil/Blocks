//! `blocks-geometry`: Unified `GeometrySource` trait bridging both implicit SDFs
//! (Clay / Fidget JIT + Rhai) and explicit/faceted CAD meshes (Sprint `face_pick_id`
//! indexed meshes, STL, and 3MF) onto the shared `blocks-grid` brick-sparse backbone.

pub mod fidget_source;
pub mod mesh_source;
pub mod primitives;

use blocks_core::{Aabb, FeatureRegion, PhysicsFlag, Result};

pub use fidget_source::{
    FeatureSdf, FidgetSource, MAX_SCRIPT_BYTES, SCRIPT_MAX_ARRAY_LEN, SCRIPT_MAX_MAP_LEN,
    SCRIPT_MAX_OPERATIONS, SCRIPT_MAX_STRING_BYTES, eval_geometry_script,
};
pub use mesh_source::{
    FLAG_GEOMETRY_SCALE_IMPLAUSIBLE, FLAG_MESH_NOT_WATERTIGHT, MAX_3MF_MODEL_BYTES,
    MAX_MESH_FILE_BYTES, MAX_MESH_TRIANGLES, MeshSource,
};
pub use primitives::{BoxSdf, CylinderSdf, GyroidBoxSdf, SphereSdf};

/// Coarse classification of an axis-aligned box (typically one `8³` brick plus halo margin).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntervalClass {
    /// Strictly inside the solid everywhere in the box (`phi < -margin`).
    CompletelyInside,
    /// Strictly outside the solid / in fluid everywhere in the box (`phi > +margin`).
    CompletelyOutside,
    /// Surface `phi = 0` may intersect or lie within `margin` of the box.
    Intersecting,
}

/// Thickness of the solid behind one named region, measured from the exact surface.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionSection {
    /// `FeatureRegion::id` (`0` = untagged surface).
    pub region_id: u16,
    pub area_m2: f64,
    /// 10th percentile (5th for an untagged surface), by area, of the distance straight through the solid [m]. A percentile
    /// and not the minimum, so that the feather edge of a wedge does not stand for the face; per
    /// region, so that a thin rib is not averaged away by the rest of the part.
    pub thickness_m: f64,
}

/// Size of a solid and the thickness behind each of its regions, independent of any voxel grid.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionSurvey {
    pub volume_m3: f64,
    pub area_m2: f64,
    /// Sorted by thickness, thinnest first.
    pub regions: Vec<RegionSection>,
}

/// Common geometry interface consumed by `blocks-grid`.
///
/// Sign convention (standard SDF):
/// - `phi(x) < 0` inside the solid body
/// - `phi(x) = 0` on the exact boundary surface
/// - `phi(x) > 0` in void / fluid exterior
/// - Outward unit normal `n(x) = grad(phi) / |grad(phi)|` points from solid into void/fluid.
pub trait GeometrySource: Send + Sync {
    /// World-space bounding box of the solid geometry in metres (SI).
    fn bounds(&self) -> Aabb;

    /// Deterministic content hash for dirty-brick caching and study run keys.
    fn content_hash(&self) -> u64;

    /// Coarse classification of an entire `8³` brick (+ `margin`) to skip empty/interior bricks.
    fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass;

    /// Batch-evaluate signed distance `phi(x)` (in metres) at world-space points.
    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]);

    /// Batch-evaluate both Lipschitz-normalized signed distance `phi(x)` and outward unit normal `n(x)`.
    ///
    /// Default implementation uses `eval_sdf_batch` + central finite differences; backends with
    /// exact autodiff (`FidgetSource`) or exact closest-triangle queries (`MeshSource`) override this
    /// for higher speed and accuracy.
    fn eval_sdf_and_normal_batch(
        &self,
        points: &[[f32; 3]],
        eps: f32,
        out_phi: &mut [f32],
        out_normals: &mut [[f32; 3]],
    ) {
        self.eval_sdf_batch(points, out_phi);
        let n = points.len();
        if n == 0 {
            return;
        }
        let mut probe = Vec::with_capacity(n * 6);
        for p in points {
            probe.push([p[0] + eps, p[1], p[2]]);
            probe.push([p[0] - eps, p[1], p[2]]);
            probe.push([p[0], p[1] + eps, p[2]]);
            probe.push([p[0], p[1] - eps, p[2]]);
            probe.push([p[0], p[1], p[2] + eps]);
            probe.push([p[0], p[1], p[2] - eps]);
        }
        let mut vals = vec![0.0f32; probe.len()];
        self.eval_sdf_batch(&probe, &mut vals);
        let inv_2eps = 0.5 / eps;
        for i in 0..n {
            let base = i * 6;
            let gx = (vals[base] - vals[base + 1]) * inv_2eps;
            let gy = (vals[base + 2] - vals[base + 3]) * inv_2eps;
            let gz = (vals[base + 4] - vals[base + 5]) * inv_2eps;
            let len = (gx * gx + gy * gy + gz * gz).sqrt();
            if len > 1e-12 {
                out_normals[i] = [gx / len, gy / len, gz / len];
                out_phi[i] /= len;
            } else {
                out_normals[i] = [0.0, 0.0, 1.0];
            }
        }
    }

    /// Check that the source can be solved at all (finite, ordered bounds; a solid that does
    /// not reach through its bounds; ...). `BrickGrid::build` calls this before allocating.
    fn validate(&self) -> Result<()> {
        Ok(())
    }

    /// The first SDF evaluation failure since the source was created, if any. A batch whose
    /// evaluation failed is filled with NaN; the grid build turns this into an error instead of
    /// meshing garbage.
    fn evaluation_error(&self) -> Option<String> {
        None
    }

    /// Non-fatal findings from ingesting the geometry (a mesh that is not watertight, a size
    /// that suggests a unit mistake). The engine attaches them to every `ConfidenceReport`.
    fn ingestion_flags(&self) -> Vec<PhysicsFlag> {
        Vec::new()
    }

    /// Measure the solid's sections, or `None` for a source that has no explicit surface.
    fn section_survey(&self) -> Option<SectionSurvey> {
        None
    }

    /// Named boundary/body feature regions (`id >= 1`; `0` is reserved for untagged wall/interior).
    fn feature_regions(&self) -> &[FeatureRegion];

    /// Assigns each boundary voxel to its owning named region ID (`0` if untagged).
    fn tag_boundary_voxels(
        &self,
        points: &[[f32; 3]],
        normals: &[[f32; 3]],
        voxel_size: f32,
        out_tags: &mut [u16],
    );
}

/// FNV-1a 64-bit hash helper for deterministic geometry content hashes.
pub(crate) fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
