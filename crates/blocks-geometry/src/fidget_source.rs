//! Exact implicit SDF backend powered by `fidget` (JIT + interval arithmetic + autodiff Grad).
//!
//! Directly consumes Clay `fidget::context::Tree` expressions in-process or Rhai scripts over IPC.

use blocks_core::{Aabb, BlocksError, FeatureRegion, Result};
use fidget::context::Tree;
use fidget::eval::{BulkEvaluator, Function, TracingEvaluator};
use fidget::jit::{JitFunction, JitShape};
use fidget::shape::{EzShape, ShapeTape};
use fidget::types::{Grad, Interval};

use crate::{GeometrySource, IntervalClass, fnv1a_hash};

type IntervalTape = ShapeTape<<<JitFunction as Function>::IntervalEval as TracingEvaluator>::Tape>;
type FloatSliceTape = ShapeTape<<<JitFunction as Function>::FloatSliceEval as BulkEvaluator>::Tape>;
type GradSliceTape = ShapeTape<<<JitFunction as Function>::GradSliceEval as BulkEvaluator>::Tape>;

/// Named feature region defined by its own implicit SDF (e.g., Clay `feature("bolt_hole_1", ...)`).
pub struct FeatureSdf {
    pub region: FeatureRegion,
    float_tape: FloatSliceTape,
}

impl FeatureSdf {
    pub fn from_tree(region: FeatureRegion, tree: Tree) -> Self {
        let shape = JitShape::from(tree);
        let float_tape = shape.ez_float_slice_tape();
        Self { region, float_tape }
    }
}

/// Fidget-backed `GeometrySource` supporting interval-arithmetic `8³` brick culling and
/// single-pass JIT autodiff `Grad` evaluation for exact normals & Lipschitz-normalized distance.
pub struct FidgetSource {
    bounds: Aabb,
    hash: u64,
    /// Optional coordinate scale from world metres to model units (e.g., `1000.0` for Clay mm scripts).
    world_to_model_scale: f32,
    interval_tape: IntervalTape,
    float_tape: FloatSliceTape,
    grad_tape: GradSliceTape,
    regions: Vec<FeatureRegion>,
    feature_sdfs: Vec<FeatureSdf>,
}

impl FidgetSource {
    /// Create a `FidgetSource` directly from a `fidget::context::Tree` in metres (`scale = 1.0`).
    pub fn from_tree(tree: Tree, bounds: Aabb, hash_seed: u64) -> Self {
        Self::from_tree_scaled(tree, bounds, 1.0, hash_seed)
    }

    /// Create a `FidgetSource` from a `Tree` whose coordinates are in scaled units
    /// (pass `world_to_model_scale = 1000.0` for Clay millimetre scripts so `blocks-grid` stays SI).
    pub fn from_tree_scaled(
        tree: Tree,
        bounds: Aabb,
        world_to_model_scale: f32,
        hash_seed: u64,
    ) -> Self {
        let shape = JitShape::from(tree);
        let interval_tape = shape.ez_interval_tape();
        let float_tape = shape.ez_float_slice_tape();
        let grad_tape = shape.ez_grad_slice_tape();
        Self {
            bounds,
            hash: hash_seed,
            world_to_model_scale,
            interval_tape,
            float_tape,
            grad_tape,
            regions: Vec::new(),
            feature_sdfs: Vec::new(),
        }
    }

    /// Compile a Rhai SDF script (using `fidget::rhai::engine()`) into a `FidgetSource`.
    pub fn from_rhai(script: &str, bounds: Aabb, world_to_model_scale: f32) -> Result<Self> {
        let engine = fidget::rhai::engine();
        let tree: Tree = engine
            .eval(script)
            .map_err(|e| BlocksError::InvalidGeometry(format!("fidget rhai eval failed: {e}")))?;
        let hash = fnv1a_hash(script.as_bytes());
        Ok(Self::from_tree_scaled(
            tree,
            bounds,
            world_to_model_scale,
            hash,
        ))
    }

    /// Attach a named feature SDF used to tag boundary voxels with `region.id`.
    pub fn with_feature_sdf(mut self, feature: FeatureSdf) -> Self {
        self.regions.push(feature.region.clone());
        self.feature_sdfs.push(feature);
        self
    }

    /// Build a gyroid TPMS inside a bounding box `[-half, +half]^3` (for M0 benchmarks).
    /// Period `cell_size` in metres; `wall_thickness` in metres.
    pub fn gyroid_in_box(half_extent: [f32; 3], cell_size: f32, wall_thickness: f32) -> Self {
        let k = std::f32::consts::TAU / cell_size;
        let x = Tree::x();
        let y = Tree::y();
        let z = Tree::z();
        let kx = x.clone() * Tree::constant(k);
        let ky = y.clone() * Tree::constant(k);
        let kz = z.clone() * Tree::constant(k);
        // Gyroid: sin(kx)*cos(ky) + sin(ky)*cos(kz) + sin(kz)*cos(kx)
        let g = kx.clone().sin() * ky.clone().cos()
            + ky.clone().sin() * kz.clone().cos()
            + kz.clone().sin() * kx.clone().cos();
        // Sheet gyroid of thickness t: |g| / k - t/2 <= 0
        let gyroid_sheet =
            g.abs() * Tree::constant(1.0 / k) - Tree::constant(0.5 * wall_thickness);
        // Box SDF: max(|x|-hx, |y|-hy, |z|-hz)
        let bx = x.abs() - Tree::constant(half_extent[0]);
        let by = y.abs() - Tree::constant(half_extent[1]);
        let bz = z.abs() - Tree::constant(half_extent[2]);
        let box_sdf = bx.max(by).max(bz);
        let tree = gyroid_sheet.max(box_sdf);
        let bounds = Aabb::new(
            [-half_extent[0], -half_extent[1], -half_extent[2]],
            half_extent,
        );
        let seed = fnv1a_hash(
            format!("gyroid:{half_extent:?}:{cell_size}:{wall_thickness}").as_bytes(),
        );
        Self::from_tree(tree, bounds, seed)
    }
}

impl GeometrySource for FidgetSource {
    fn bounds(&self) -> Aabb {
        self.bounds
    }

    fn content_hash(&self) -> u64 {
        self.hash
    }

    fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
        let s = self.world_to_model_scale;
        let m = margin * s;
        let ix = Interval::new((aabb.min[0] - margin) * s, (aabb.max[0] + margin) * s);
        let iy = Interval::new((aabb.min[1] - margin) * s, (aabb.max[1] + margin) * s);
        let iz = Interval::new((aabb.min[2] - margin) * s, (aabb.max[2] + margin) * s);

        let mut eval = JitShape::new_interval_eval();
        match eval.eval(&self.interval_tape, ix, iy, iz) {
            Ok((v, _)) if v.lower().is_finite() && v.lower() > m => {
                IntervalClass::CompletelyOutside
            }
            Ok((v, _)) if v.upper().is_finite() && v.upper() < -m => {
                IntervalClass::CompletelyInside
            }
            _ => IntervalClass::Intersecting,
        }
    }

    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        debug_assert_eq!(points.len(), out_phi.len());
        if points.is_empty() {
            return;
        }
        let s = self.world_to_model_scale;
        let inv_s = 1.0 / s;
        let xs: Vec<f32> = points.iter().map(|p| p[0] * s).collect();
        let ys: Vec<f32> = points.iter().map(|p| p[1] * s).collect();
        let zs: Vec<f32> = points.iter().map(|p| p[2] * s).collect();

        let mut eval = JitShape::new_float_slice_eval();
        if let Ok(vals) = eval.eval(&self.float_tape, &xs, &ys, &zs) {
            for (dst, &v) in out_phi.iter_mut().zip(vals.iter()) {
                *dst = if v.is_finite() { v * inv_s } else { 1e6 };
            }
        }
    }

    fn eval_sdf_and_normal_batch(
        &self,
        points: &[[f32; 3]],
        _eps: f32,
        out_phi: &mut [f32],
        out_normals: &mut [[f32; 3]],
    ) {
        debug_assert_eq!(points.len(), out_phi.len());
        debug_assert_eq!(points.len(), out_normals.len());
        if points.is_empty() {
            return;
        }
        let s = self.world_to_model_scale;
        let inv_s = 1.0 / s;
        let xs: Vec<Grad> = points.iter().map(|p| Grad::new(p[0] * s, 1.0, 0.0, 0.0)).collect();
        let ys: Vec<Grad> = points.iter().map(|p| Grad::new(p[1] * s, 0.0, 1.0, 0.0)).collect();
        let zs: Vec<Grad> = points.iter().map(|p| Grad::new(p[2] * s, 0.0, 0.0, 1.0)).collect();

        let mut eval = JitShape::new_grad_slice_eval();
        if let Ok(grads) = eval.eval(&self.grad_tape, &xs, &ys, &zs) {
            for (i, g) in grads.iter().enumerate() {
                let gx = g.dx;
                let gy = g.dy;
                let gz = g.dz;
                let norm = (gx * gx + gy * gy + gz * gz).sqrt();
                if g.v.is_finite() && norm.is_finite() && norm > 1e-12 {
                    // Lipschitz-normalized signed distance: phi_hat = (v / |grad v|) / s
                    out_phi[i] = (g.v / norm) * inv_s;
                    out_normals[i] = [gx / norm, gy / norm, gz / norm];
                } else {
                    out_phi[i] = if g.v.is_finite() { g.v * inv_s } else { 1e6 };
                    out_normals[i] = [0.0, 0.0, 1.0];
                }
            }
        }
    }

    fn feature_regions(&self) -> &[FeatureRegion] {
        &self.regions
    }

    fn tag_boundary_voxels(
        &self,
        points: &[[f32; 3]],
        _normals: &[[f32; 3]],
        voxel_size: f32,
        out_tags: &mut [u16],
    ) {
        out_tags.fill(0);
        if points.is_empty() || self.feature_sdfs.is_empty() {
            return;
        }
        let s = self.world_to_model_scale;
        let inv_s = 1.0 / s;
        let tol = 0.75 * voxel_size;
        let xs: Vec<f32> = points.iter().map(|p| p[0] * s).collect();
        let ys: Vec<f32> = points.iter().map(|p| p[1] * s).collect();
        let zs: Vec<f32> = points.iter().map(|p| p[2] * s).collect();
        let mut best_dist = vec![tol; points.len()];
        let mut eval = JitShape::new_float_slice_eval();

        for feat in &self.feature_sdfs {
            if let Ok(vals) = eval.eval(&feat.float_tape, &xs, &ys, &zs) {
                for (i, &v) in vals.iter().enumerate() {
                    let d = (v * inv_s).abs();
                    if d < best_dist[i] {
                        best_dist[i] = d;
                        out_tags[i] = feat.region.id;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rhai_script_with_mm_scale_and_feature_tagging() {
        // Clay-style mm script: sphere of radius 25 mm centered at origin
        let script = "sqrt(x*x + y*y + z*z) - 25.0";
        let bounds = Aabb::new([-0.025, -0.025, -0.025], [0.025, 0.025, 0.025]);
        let top_cap = FeatureSdf::from_tree(
            FeatureRegion {
                id: 7,
                name: "top_cap".into(),
                entity_ref: None,
            },
            Tree::z() - Tree::constant(25.0),
        );
        let src = FidgetSource::from_rhai(script, bounds, 1000.0)
            .unwrap()
            .with_feature_sdf(top_cap);

        let mut phi = [0.0f32; 2];
        let mut normals = [[0.0f32; 3]; 2];
        src.eval_sdf_and_normal_batch(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 0.025]],
            1e-4,
            &mut phi,
            &mut normals,
        );
        assert!((phi[0] + 0.025).abs() < 1e-5, "center phi={}", phi[0]);
        assert!(phi[1].abs() < 1e-5, "surface phi={}", phi[1]);
        assert!((normals[1][2] - 1.0).abs() < 1e-5, "normal={:?}", normals[1]);

        let mut tags = [0u16; 1];
        src.tag_boundary_voxels(&[[0.0, 0.0, 0.025]], &[[0.0, 0.0, 1.0]], 0.002, &mut tags);
        assert_eq!(tags[0], 7);
    }
}
