//! Exact implicit SDF backend powered by `fidget` (JIT + interval arithmetic + autodiff Grad).
//!
//! Directly consumes Clay `fidget::context::Tree` expressions in-process or Rhai scripts over IPC.

use std::sync::{Mutex, OnceLock};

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

/// Longest geometry or feature script accepted [bytes].
pub const MAX_SCRIPT_BYTES: usize = 256 * 1024;
/// Rhai operation budget for one script evaluation.
pub const SCRIPT_MAX_OPERATIONS: u64 = 50_000;
/// Longest string a script may build [bytes].
pub const SCRIPT_MAX_STRING_BYTES: usize = 64 * 1024;
/// Largest array a script may build [elements].
pub const SCRIPT_MAX_ARRAY_LEN: usize = 10_000;
/// Largest object map a script may build [entries].
pub const SCRIPT_MAX_MAP_LEN: usize = 1_000;
/// Deepest function call nesting a script may reach.
pub const SCRIPT_MAX_CALL_LEVELS: usize = 32;
/// A boundary voxel within this many voxel sizes of a feature's zero level may take its tag.
pub const FEATURE_TAG_TOLERANCE_VOXELS: f32 = 0.75;
/// Smallest |cos| between a feature's gradient and the body normal for the voxel to be tagged.
/// Just under cos 45 deg: at a square edge the voxels whose single cut plane blends the two faces
/// are split between them by whichever normal dominates, so neither face collects the other's
/// strip of area.
pub const FEATURE_TAG_MIN_ALIGNMENT: f32 = 0.7;
/// Samples per edge on each bounds face for the unbounded-SDF check.
const BOUNDS_FACE_SAMPLES: usize = 17;
/// The solid may dip below the bounds faces by this fraction of the largest bounds extent
/// before the source is rejected as unbounded (absorbs round-off of tightly fitted bounds).
const UNBOUNDED_TOLERANCE_FRACTION: f32 = 1e-4;

/// Evaluate a geometry or feature script to a Fidget tree.
///
/// Every script runs on Fidget's Rhai engine with hard resource limits (operation budget,
/// string/array/map sizes, call depth) so it can neither exhaust memory nor run unbounded.
/// `what` names the script in the error message.
pub fn eval_geometry_script(what: &str, script: &str) -> Result<Tree> {
    if script.len() > MAX_SCRIPT_BYTES {
        return Err(BlocksError::InvalidGeometry(format!(
            "{what} is {} bytes long; the limit is {MAX_SCRIPT_BYTES} bytes",
            script.len()
        )));
    }
    let mut engine = fidget::rhai::engine();
    engine.set_max_operations(SCRIPT_MAX_OPERATIONS);
    engine.set_max_string_size(SCRIPT_MAX_STRING_BYTES);
    engine.set_max_array_size(SCRIPT_MAX_ARRAY_LEN);
    engine.set_max_map_size(SCRIPT_MAX_MAP_LEN);
    engine.set_max_call_levels(SCRIPT_MAX_CALL_LEVELS);
    engine
        .eval::<Tree>(script)
        .map_err(|e| BlocksError::InvalidGeometry(format!("{what}: rhai evaluation failed: {e}")))
}

fn hash_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn region_hash(region: &FeatureRegion, seed: u64) -> u64 {
    let mut h = hash_mix(seed, &region.id.to_le_bytes());
    h = hash_mix(h, region.name.as_bytes());
    h = hash_mix(h, &[0xff]);
    if let Some(e) = &region.entity_ref {
        h = hash_mix(h, e.as_bytes());
    }
    hash_mix(h, &[0xfe])
}

/// Named feature region defined by its own implicit SDF (e.g., Clay `feature("bolt_hole_1", ...)`).
pub struct FeatureSdf {
    pub region: FeatureRegion,
    float_tape: FloatSliceTape,
    grad_tape: GradSliceTape,
    /// Hash of the region identity and, when built from a script, the script text.
    content_hash: u64,
}

impl FeatureSdf {
    /// Feature from an already built tree. The tree itself cannot be hashed, so the parent
    /// source's `hash_seed` must already cover it (Clay hashes the whole design).
    pub fn from_tree(region: FeatureRegion, tree: Tree) -> Self {
        let content_hash = region_hash(&region, 0xcbf29ce484222325);
        let shape = JitShape::from(tree);
        let float_tape = shape.ez_float_slice_tape();
        let grad_tape = shape.ez_grad_slice_tape();
        Self {
            region,
            float_tape,
            grad_tape,
            content_hash,
        }
    }

    /// Feature from a Rhai SDF expression, evaluated under the script limits. The script text
    /// is part of the feature's content hash.
    pub fn from_rhai(region: FeatureRegion, script: &str) -> Result<Self> {
        let tree = eval_geometry_script(&format!("feature '{}' script", region.name), script)?;
        let mut f = Self::from_tree(region, tree);
        f.content_hash = hash_mix(f.content_hash, script.as_bytes());
        Ok(f)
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
    /// First evaluation failure, kept so the grid build can fail instead of using garbage.
    eval_error: Mutex<Option<String>>,
    /// Cached outcome of [`GeometrySource::validate`].
    validated: OnceLock<std::result::Result<(), (bool, String)>>,
}

impl FidgetSource {
    /// Create a `FidgetSource` directly from a `fidget::context::Tree` in metres (`scale = 1.0`).
    pub fn from_tree(tree: Tree, bounds: Aabb, hash_seed: u64) -> Self {
        Self::from_tree_scaled(tree, bounds, 1.0, hash_seed)
    }

    /// Create a `FidgetSource` from a `Tree` whose coordinates are in scaled units
    /// (pass `world_to_model_scale = 1000.0` for Clay millimetre scripts so `blocks-grid` stays SI).
    ///
    /// `hash_seed` must identify the tree; bounds and scale are mixed into the content hash
    /// here. Bounds and scale are checked by [`GeometrySource::validate`], which every grid
    /// build calls first, so an invalid source can be constructed but never solved.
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
        let mut hash = hash_seed;
        for v in bounds.min.iter().chain(bounds.max.iter()) {
            hash = hash_mix(hash, &v.to_bits().to_le_bytes());
        }
        hash = hash_mix(hash, &world_to_model_scale.to_bits().to_le_bytes());
        Self {
            bounds,
            hash,
            world_to_model_scale,
            interval_tape,
            float_tape,
            grad_tape,
            regions: Vec::new(),
            feature_sdfs: Vec::new(),
            eval_error: Mutex::new(None),
            validated: OnceLock::new(),
        }
    }

    /// Compile a Rhai SDF script (under the [`eval_geometry_script`] limits) into a
    /// `FidgetSource`. Bounds and scale are validated and the solid must not extend beyond
    /// `bounds` (`BlocksError::UnboundedSdf`).
    pub fn from_rhai(script: &str, bounds: Aabb, world_to_model_scale: f32) -> Result<Self> {
        check_bounds_and_scale(bounds, world_to_model_scale)?;
        let tree = eval_geometry_script("geometry script", script)?;
        let hash = fnv1a_hash(script.as_bytes());
        let src = Self::from_tree_scaled(tree, bounds, world_to_model_scale, hash);
        src.validate()?;
        Ok(src)
    }

    /// Attach a named feature SDF used to tag boundary voxels with `region.id`.
    pub fn with_feature_sdf(mut self, feature: FeatureSdf) -> Self {
        self.hash = hash_mix(self.hash, &feature.content_hash.to_le_bytes());
        self.regions.push(feature.region.clone());
        self.feature_sdfs.push(feature);
        self
    }

    fn record_eval_error(&self, what: &str, detail: String) {
        if let Ok(mut slot) = self.eval_error.lock()
            && slot.is_none()
        {
            *slot = Some(format!("{what}: {detail}"));
        }
    }

    /// Sample the six faces of `bounds`; the solid (`phi < 0`) must not reach through them.
    fn check_bounded(&self) -> std::result::Result<(), (bool, String)> {
        let b = self.bounds;
        let size = b.size();
        let tol = UNBOUNDED_TOLERANCE_FRACTION * size[0].max(size[1]).max(size[2]);
        let n = BOUNDS_FACE_SAMPLES;
        let mut pts: Vec<[f32; 3]> = Vec::with_capacity(6 * n * n);
        for face in 0..6 {
            let axis = face / 2;
            let fixed = if face % 2 == 0 {
                b.min[axis]
            } else {
                b.max[axis]
            };
            let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
            for i in 0..n {
                for j in 0..n {
                    let mut p = [0.0f32; 3];
                    p[axis] = fixed;
                    p[ua] = b.min[ua] + size[ua] * (i as f32 / (n - 1) as f32);
                    p[va] = b.min[va] + size[va] * (j as f32 / (n - 1) as f32);
                    pts.push(p);
                }
            }
        }
        let mut phi = vec![0.0f32; pts.len()];
        self.eval_sdf_batch(&pts, &mut phi);
        if let Some(e) = self.evaluation_error() {
            return Err((false, e));
        }
        let mut worst: Option<(usize, f32)> = None;
        for (i, &v) in phi.iter().enumerate() {
            if v.is_nan() {
                return Err((
                    false,
                    format!("the SDF is NaN at {:?} on the bounds", pts[i]),
                ));
            }
            if v < -tol && worst.is_none_or(|(_, w)| v < w) {
                worst = Some((i, v));
            }
        }
        match worst {
            None => Ok(()),
            Some((i, v)) => {
                let face = blocks_core::DOMAIN_FACE_NAMES[i / (n * n)];
                Err((
                    true,
                    format!(
                        "the solid extends beyond the given bounds: the SDF is {v:.4e} m (inside) at {:?} on the {face} face of bounds {:?}..{:?}; enlarge the bounds so they enclose the whole body",
                        pts[i], b.min, b.max
                    ),
                ))
            }
        }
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
        let gyroid_sheet = g.abs() * Tree::constant(1.0 / k) - Tree::constant(0.5 * wall_thickness);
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
        let seed =
            fnv1a_hash(format!("gyroid:{half_extent:?}:{cell_size}:{wall_thickness}").as_bytes());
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
        match eval.eval(&self.float_tape, &xs, &ys, &zs) {
            Ok(vals) => {
                for (dst, &v) in out_phi.iter_mut().zip(vals.iter()) {
                    // +/-inf keeps its sign as a far-away distance; NaN stays NaN and is
                    // rejected by the grid build.
                    *dst = if v.is_infinite() {
                        v.signum() * 1e6
                    } else {
                        v * inv_s
                    };
                }
            }
            Err(e) => {
                // Never leave the caller's buffer as it was (zeros read as "on the surface").
                out_phi.fill(f32::NAN);
                self.record_eval_error("SDF evaluation failed", e.to_string());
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
        let xs: Vec<Grad> = points
            .iter()
            .map(|p| Grad::new(p[0] * s, 1.0, 0.0, 0.0))
            .collect();
        let ys: Vec<Grad> = points
            .iter()
            .map(|p| Grad::new(p[1] * s, 0.0, 1.0, 0.0))
            .collect();
        let zs: Vec<Grad> = points
            .iter()
            .map(|p| Grad::new(p[2] * s, 0.0, 0.0, 1.0))
            .collect();

        let mut eval = JitShape::new_grad_slice_eval();
        match eval.eval(&self.grad_tape, &xs, &ys, &zs) {
            Ok(grads) => {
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
                        out_phi[i] = if g.v.is_infinite() {
                            g.v.signum() * 1e6
                        } else {
                            g.v * inv_s
                        };
                        out_normals[i] = [0.0, 0.0, 1.0];
                    }
                }
            }
            Err(e) => {
                out_phi.fill(f32::NAN);
                out_normals.fill([0.0, 0.0, 1.0]);
                self.record_eval_error("SDF gradient evaluation failed", e.to_string());
            }
        }
    }

    fn validate(&self) -> Result<()> {
        check_bounds_and_scale(self.bounds, self.world_to_model_scale)?;
        match self.validated.get_or_init(|| self.check_bounded()) {
            Ok(()) => Ok(()),
            Err((true, msg)) => Err(BlocksError::UnboundedSdf(msg.clone())),
            Err((false, msg)) => Err(BlocksError::InvalidGeometry(msg.clone())),
        }
    }

    fn evaluation_error(&self) -> Option<String> {
        self.eval_error.lock().ok().and_then(|slot| slot.clone())
    }

    fn feature_regions(&self) -> &[FeatureRegion] {
        &self.regions
    }

    /// A boundary voxel is tagged with a feature when (a) the feature's SDF is within
    /// 0.75 voxel of zero there and (b) the feature surface is locally the body surface: the
    /// feature's gradient is within about 45 degrees of the body normal (either sign). Without (b) the
    /// strip of every neighbouring face within 0.75 voxel of the feature would be tagged too,
    /// inflating the region's area and the pressure/traction load applied on it.
    fn tag_boundary_voxels(
        &self,
        points: &[[f32; 3]],
        normals: &[[f32; 3]],
        voxel_size: f32,
        out_tags: &mut [u16],
    ) {
        out_tags.fill(0);
        if points.is_empty() || self.feature_sdfs.is_empty() {
            return;
        }
        let s = self.world_to_model_scale;
        let inv_s = 1.0 / s;
        let tol = FEATURE_TAG_TOLERANCE_VOXELS * voxel_size;
        let mut best_dist = vec![tol; points.len()];
        let mut eval = JitShape::new_grad_slice_eval();
        let mut near: Vec<usize> = Vec::new();
        let (mut xs, mut ys, mut zs): (Vec<Grad>, Vec<Grad>, Vec<Grad>) =
            (Vec::new(), Vec::new(), Vec::new());
        let fxs: Vec<f32> = points.iter().map(|p| p[0] * s).collect();
        let fys: Vec<f32> = points.iter().map(|p| p[1] * s).collect();
        let fzs: Vec<f32> = points.iter().map(|p| p[2] * s).collect();
        let mut feval = JitShape::new_float_slice_eval();

        for feat in &self.feature_sdfs {
            let fail = |e: String| {
                // A feature that cannot be evaluated must not silently tag nothing.
                self.record_eval_error(
                    &format!("feature '{}' SDF evaluation failed", feat.region.name),
                    e,
                );
            };
            let vals = match feval.eval(&feat.float_tape, &fxs, &fys, &fzs) {
                Ok(v) => v,
                Err(e) => {
                    fail(e.to_string());
                    continue;
                }
            };
            near.clear();
            near.extend(
                vals.iter()
                    .enumerate()
                    .filter(|&(i, &v)| (v * inv_s).abs() < best_dist[i])
                    .map(|(i, _)| i),
            );
            if near.is_empty() {
                continue;
            }
            xs.clear();
            ys.clear();
            zs.clear();
            for &i in &near {
                xs.push(Grad::new(fxs[i], 1.0, 0.0, 0.0));
                ys.push(Grad::new(fys[i], 0.0, 1.0, 0.0));
                zs.push(Grad::new(fzs[i], 0.0, 0.0, 1.0));
            }
            let grads = match eval.eval(&feat.grad_tape, &xs, &ys, &zs) {
                Ok(g) => g,
                Err(e) => {
                    fail(e.to_string());
                    continue;
                }
            };
            for (&i, g) in near.iter().zip(grads.iter()) {
                let d = (g.v * inv_s).abs();
                let len = (g.dx * g.dx + g.dy * g.dy + g.dz * g.dz).sqrt();
                let n = normals[i];
                // A vanishing gradient (e.g. on a medial axis) gives no direction to compare.
                let aligned = len <= 1e-12
                    || !len.is_finite()
                    || ((g.dx * n[0] + g.dy * n[1] + g.dz * n[2]) / len).abs()
                        >= FEATURE_TAG_MIN_ALIGNMENT;
                if aligned && d < best_dist[i] {
                    best_dist[i] = d;
                    out_tags[i] = feat.region.id;
                }
            }
        }
    }
}

/// Bounds must be finite and strictly ordered on every axis; the scale finite and positive.
fn check_bounds_and_scale(bounds: Aabb, world_to_model_scale: f32) -> Result<()> {
    for a in 0..3 {
        let (lo, hi) = (bounds.min[a], bounds.max[a]);
        if !(lo.is_finite() && hi.is_finite()) {
            return Err(BlocksError::InvalidGeometry(format!(
                "geometry bounds must be finite, got {:?}..{:?}",
                bounds.min, bounds.max
            )));
        }
        // Written so NaN fails too.
        if lo.partial_cmp(&hi) != Some(std::cmp::Ordering::Less) {
            return Err(BlocksError::InvalidGeometry(format!(
                "geometry bounds must satisfy min < max on every axis, got {:?}..{:?} (axis {a})",
                bounds.min, bounds.max
            )));
        }
    }
    if !(world_to_model_scale.is_finite() && world_to_model_scale > 0.0) {
        return Err(BlocksError::InvalidGeometry(format!(
            "world_to_model_scale = {world_to_model_scale} must be finite and > 0"
        )));
    }
    Ok(())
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
        assert!(
            (normals[1][2] - 1.0).abs() < 1e-5,
            "normal={:?}",
            normals[1]
        );

        let mut tags = [0u16; 1];
        src.tag_boundary_voxels(&[[0.0, 0.0, 0.025]], &[[0.0, 0.0, 1.0]], 0.002, &mut tags);
        assert_eq!(tags[0], 7);
        // Within the 0.75 voxel tolerance but on a surface perpendicular to the feature (the
        // strip of a neighbouring face): not part of the feature region.
        src.tag_boundary_voxels(&[[0.0, 0.0, 0.025]], &[[1.0, 0.0, 0.0]], 0.002, &mut tags);
        assert_eq!(tags[0], 0);
        // Beyond the tolerance: not tagged whatever the normal.
        src.tag_boundary_voxels(&[[0.0, 0.0, 0.0232]], &[[0.0, 0.0, 1.0]], 0.002, &mut tags);
        assert_eq!(tags[0], 0);
    }

    fn unit_bounds() -> Aabb {
        Aabb::new([-0.03, -0.03, -0.03], [0.03, 0.03, 0.03])
    }

    fn err_of(r: Result<FidgetSource>) -> BlocksError {
        match r {
            Ok(_) => panic!("expected an error"),
            Err(e) => e,
        }
    }

    #[test]
    fn scripts_are_bounded_in_operations_strings_arrays_and_maps() {
        let b = unit_bounds();
        // Runaway loop: operation budget.
        let e = err_of(FidgetSource::from_rhai(
            "let i = 0; loop { i += 1; } x",
            b,
            1.0,
        ));
        assert_eq!(e.code(), "invalid_geometry");
        // Exponential string growth: string size limit (well inside the operation budget).
        let e = err_of(FidgetSource::from_rhai(
            "let s = \"xxxxxxxxxxxxxxxx\"; for i in 0..40 { s += s; } x",
            b,
            1.0,
        ));
        assert!(e.to_string().to_lowercase().contains("string"), "{e}");
        // Exponential array growth: array size limit.
        let e = err_of(FidgetSource::from_rhai(
            "let a = [1, 2, 3, 4]; for i in 0..40 { a += a; } x",
            b,
            1.0,
        ));
        assert!(e.to_string().to_lowercase().contains("array"), "{e}");
        // Map growth: map size limit.
        let e = err_of(FidgetSource::from_rhai(
            "let m = #{}; for i in 0..5000 { m[`k${i}`] = i; } x",
            b,
            1.0,
        ));
        assert_eq!(e.code(), "invalid_geometry");
        // Oversized script text.
        let big = format!("{} x", " ".repeat(MAX_SCRIPT_BYTES + 1));
        let e = err_of(FidgetSource::from_rhai(&big, b, 1.0));
        assert!(e.to_string().contains("bytes"), "{e}");
        // A script that does not produce a shape is an error, not a solid brick.
        let e = err_of(FidgetSource::from_rhai("42", b, 1.0));
        assert_eq!(e.code(), "invalid_geometry");
    }

    #[test]
    fn bounds_and_scale_are_validated() {
        let sphere = "sqrt(x*x + y*y + z*z) - 0.02";
        for (min, max) in [
            ([0.0f32, 0.0, 0.0], [0.0f32, 0.0, 0.0]),
            ([0.03, -0.03, -0.03], [-0.03, 0.03, 0.03]),
            ([f32::NAN, -0.03, -0.03], [0.03, 0.03, 0.03]),
            ([-0.03, -0.03, -0.03], [f32::INFINITY, 0.03, 0.03]),
            ([-0.03, -0.03, 0.01], [0.03, 0.03, 0.01]),
        ] {
            let e = err_of(FidgetSource::from_rhai(sphere, Aabb::new(min, max), 1.0));
            assert_eq!(e.code(), "invalid_geometry", "{min:?}..{max:?}: {e}");
        }
        for scale in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let e = err_of(FidgetSource::from_rhai(sphere, unit_bounds(), scale));
            assert!(e.to_string().contains("world_to_model_scale"), "{e}");
        }
        FidgetSource::from_rhai(sphere, unit_bounds(), 1.0).unwrap();
        // The in-process constructor cannot fail, so the same checks run in `validate`.
        let bad = FidgetSource::from_tree_scaled(Tree::x(), unit_bounds(), 0.0, 1);
        assert!(bad.validate().is_err());
    }

    #[test]
    fn a_solid_reaching_through_the_bounds_is_an_unbounded_sdf_error() {
        // Sphere of radius 40 mm inside bounds of +/-30 mm: truncated on every face.
        let e = err_of(FidgetSource::from_rhai(
            "sqrt(x*x + y*y + z*z) - 0.04",
            unit_bounds(),
            1.0,
        ));
        assert_eq!(e.code(), "unbounded_sdf");
        assert!(e.to_string().contains("bounds"), "{e}");
        // A half-space is unbounded whatever the bounds are.
        let e = err_of(FidgetSource::from_rhai("z - 0.01", unit_bounds(), 1.0));
        assert_eq!(e.code(), "unbounded_sdf");
        // A box that exactly fills the bounds touches them (phi = 0) and is accepted.
        FidgetSource::from_rhai(
            "max(max(abs(x) - 0.03, abs(y) - 0.03), abs(z) - 0.03)",
            unit_bounds(),
            1.0,
        )
        .unwrap();
        // The same check guards sources built from a tree.
        let half = FidgetSource::from_tree(Tree::z(), unit_bounds(), 7);
        assert_eq!(half.validate().unwrap_err().code(), "unbounded_sdf");
    }

    #[test]
    fn content_hash_covers_script_bounds_scale_and_feature_scripts() {
        let script = "sqrt(x*x + y*y + z*z) - 20.0";
        let b = unit_bounds();
        let base = FidgetSource::from_rhai(script, b, 1000.0).unwrap();
        let same = FidgetSource::from_rhai(script, b, 1000.0).unwrap();
        assert_eq!(base.content_hash(), same.content_hash());

        let bigger = Aabb::new([-0.04, -0.04, -0.04], [0.04, 0.04, 0.04]);
        let other_bounds = FidgetSource::from_rhai(script, bigger, 1000.0).unwrap();
        assert_ne!(base.content_hash(), other_bounds.content_hash());

        let other_scale = FidgetSource::from_rhai(script, b, 2000.0).unwrap();
        assert_ne!(base.content_hash(), other_scale.content_hash());

        let region = |name: &str| FeatureRegion {
            id: 1,
            name: name.into(),
            entity_ref: None,
        };
        let with_feature = |name: &str, fs: &str| {
            FidgetSource::from_rhai(script, b, 1000.0)
                .unwrap()
                .with_feature_sdf(FeatureSdf::from_rhai(region(name), fs).unwrap())
                .content_hash()
        };
        let f1 = with_feature("top", "z - 20.0");
        assert_ne!(f1, base.content_hash());
        assert_eq!(f1, with_feature("top", "z - 20.0"));
        assert_ne!(f1, with_feature("top", "z - 19.0"));
        assert_ne!(f1, with_feature("cap", "z - 20.0"));
        // A feature script is evaluated under the same limits and errors are reported.
        assert!(FeatureSdf::from_rhai(region("bad"), "loop { }").is_err());
        assert!(FeatureSdf::from_rhai(region("bad"), "\"not a shape\"").is_err());
    }
}
