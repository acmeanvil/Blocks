//! Explicit & faceted Mesh-to-SDF backend (`Sprint` face-tagged indexed meshes, STL, and 3MF).
//!
//! Uses a flat BVH for `O(log T)` closest-triangle distance + `region_id` queries and the exact
//! Van Oosterom & Strackee solid-angle generalized winding number for robust inside/outside signs.

use std::io::{Cursor, Read};
use std::path::Path;

use blocks_core::math::{cross3, dot3, len3, normalize3, sub3};
use blocks_core::{Aabb, BlocksError, FeatureRegion, Result};

use crate::{GeometrySource, IntervalClass, fnv1a_hash};

#[derive(Clone, Copy, Debug)]
struct Tri {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    normal: [f32; 3],
    bounds: Aabb,
    centroid: [f32; 3],
    region_id: u16,
}

#[derive(Clone, Debug)]
struct BvhNode {
    bounds: Aabb,
    /// If `count > 0`, leaf covering `tris[first..first + count]`.
    /// If `count == 0`, internal node with children `first` and `first + 1`.
    first: u32,
    count: u32,
    /// Total area-weighted dipole vector for fast far-field solid-angle approximation.
    dipole_center: [f32; 3],
    dipole_area_normal: [f32; 3],
    dipole_radius_sq: f32,
}

/// BVH-accelerated mesh-to-SDF `GeometrySource` preserving Sprint `face_pick_id` / `EntityRef` tags.
pub struct MeshSource {
    tris: Vec<Tri>,
    nodes: Vec<BvhNode>,
    bounds: Aabb,
    hash: u64,
    regions: Vec<FeatureRegion>,
}

impl MeshSource {
    /// Build a `MeshSource` from an indexed triangle mesh with optional per-triangle `region_id`
    /// (matching Sprint's `face_pick_id` stream). Coordinates are in metres (SI).
    pub fn from_indexed(
        vertices: &[[f32; 3]],
        indices: &[[u32; 3]],
        triangle_regions: Option<&[u16]>,
        regions: Vec<FeatureRegion>,
    ) -> Result<Self> {
        if indices.is_empty() {
            return Err(BlocksError::InvalidMesh("mesh contains zero triangles".into()));
        }
        if let Some(tr) = triangle_regions
            && tr.len() != indices.len()
        {
            return Err(BlocksError::InvalidMesh(format!(
                "triangle_regions length ({}) != indices length ({})",
                tr.len(),
                indices.len()
            )));
        }

        let mut tris = Vec::with_capacity(indices.len());
        let mut bounds = Aabb::EMPTY;
        let mut hash_bytes = Vec::with_capacity(indices.len() * 12);

        for (i, &[i0, i1, i2]) in indices.iter().enumerate() {
            let a = *vertices.get(i0 as usize).ok_or_else(|| {
                BlocksError::InvalidMesh(format!("vertex index {i0} out of bounds"))
            })?;
            let b = *vertices.get(i1 as usize).ok_or_else(|| {
                BlocksError::InvalidMesh(format!("vertex index {i1} out of bounds"))
            })?;
            let c = *vertices.get(i2 as usize).ok_or_else(|| {
                BlocksError::InvalidMesh(format!("vertex index {i2} out of bounds"))
            })?;

            let e1 = sub3(b, a);
            let e2 = sub3(c, a);
            let raw_n = cross3(e1, e2);
            if len3(raw_n) < 1e-18 {
                continue; // skip degenerate zero-area sliver triangles
            }
            let normal = normalize3(raw_n);
            let mut tb = Aabb::EMPTY;
            tb.expand_point(a);
            tb.expand_point(b);
            tb.expand_point(c);
            bounds = bounds.union(&tb);
            let centroid = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            let region_id = triangle_regions.map_or(0, |tr| tr[i]);
            tris.push(Tri {
                a,
                b,
                c,
                normal,
                bounds: tb,
                centroid,
                region_id,
            });
            for v in [a, b, c] {
                for comp in v {
                    hash_bytes.extend_from_slice(&comp.to_bits().to_le_bytes());
                }
            }
        }

        if tris.is_empty() {
            return Err(BlocksError::InvalidMesh(
                "all triangles in mesh were degenerate".into(),
            ));
        }

        let hash = fnv1a_hash(&hash_bytes);
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        let n_tris = tris.len();
        build_bvh(&mut tris, &mut nodes, 0, n_tris);

        Ok(Self {
            tris,
            nodes,
            bounds,
            hash,
            regions,
        })
    }

    /// Construct an axis-aligned box triangle mesh (12 triangles, 6 named faces with Sprint-style
    /// `EntityRef` tags `b1:F01..b1:F06`) for unit tests and verification benchmarks.
    pub fn unit_box_tagged(min: [f32; 3], max: [f32; 3]) -> Self {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let verts = [
            [x0, y0, z0], // 0
            [x1, y0, z0], // 1
            [x1, y1, z0], // 2
            [x0, y1, z0], // 3
            [x0, y0, z1], // 4
            [x1, y0, z1], // 5
            [x1, y1, z1], // 6
            [x0, y1, z1], // 7
        ];
        // Outward CCW winding on all 6 faces
        let indices = [
            [0, 3, 2], [0, 2, 1], // -Z (id 1)
            [4, 5, 6], [4, 6, 7], // +Z (id 2)
            [0, 1, 5], [0, 5, 4], // -Y (id 3)
            [3, 7, 6], [3, 6, 2], // +Y (id 4)
            [0, 4, 7], [0, 7, 3], // -X (id 5)
            [1, 2, 6], [1, 6, 5], // +X (id 6)
        ];
        let tri_regions = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6];
        let regions = vec![
            FeatureRegion { id: 1, name: "z_min".into(), entity_ref: Some("b1:F01".into()) },
            FeatureRegion { id: 2, name: "z_max".into(), entity_ref: Some("b1:F02".into()) },
            FeatureRegion { id: 3, name: "y_min".into(), entity_ref: Some("b1:F03".into()) },
            FeatureRegion { id: 4, name: "y_max".into(), entity_ref: Some("b1:F04".into()) },
            FeatureRegion { id: 5, name: "x_min".into(), entity_ref: Some("b1:F05".into()) },
            FeatureRegion { id: 6, name: "x_max".into(), entity_ref: Some("b1:F06".into()) },
        ];
        Self::from_indexed(&verts, &indices, Some(&tri_regions), regions).expect("valid box mesh")
    }

    /// Parse binary or ASCII STL bytes into a `MeshSource`, scaling coordinates by `unit_scale`
    /// (e.g. `1e-3` to convert mm STLs into SI metres).
    pub fn from_stl_bytes(bytes: &[u8], unit_scale: f32) -> Result<Self> {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        // Detect binary STL: 80-byte header + u32 triangle count + 50 bytes per triangle.
        let is_binary = if bytes.len() >= 84 {
            let tri_count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
            bytes.len() == 84 + tri_count * 50
        } else {
            false
        };

        if is_binary {
            let tri_count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
            vertices.reserve(tri_count * 3);
            indices.reserve(tri_count);
            for t in 0..tri_count {
                let off = 84 + t * 50 + 12; // skip 12-byte normal
                let base = vertices.len() as u32;
                for v in 0..3 {
                    let vo = off + v * 12;
                    let x = f32::from_le_bytes(bytes[vo..vo + 4].try_into().unwrap()) * unit_scale;
                    let y =
                        f32::from_le_bytes(bytes[vo + 4..vo + 8].try_into().unwrap()) * unit_scale;
                    let z = f32::from_le_bytes(bytes[vo + 8..vo + 12].try_into().unwrap())
                        * unit_scale;
                    vertices.push([x, y, z]);
                }
                indices.push([base, base + 1, base + 2]);
            }
        } else {
            let text = std::str::from_utf8(bytes)
                .map_err(|e| BlocksError::InvalidMesh(format!("invalid ASCII STL: {e}")))?;
            let mut tri_verts = Vec::with_capacity(3);
            for line in text.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("vertex") {
                    let coords: Vec<f32> = rest
                        .split_whitespace()
                        .filter_map(|tok| tok.parse::<f32>().ok())
                        .collect();
                    if coords.len() == 3 {
                        tri_verts.push([
                            coords[0] * unit_scale,
                            coords[1] * unit_scale,
                            coords[2] * unit_scale,
                        ]);
                        if tri_verts.len() == 3 {
                            let base = vertices.len() as u32;
                            vertices.extend_from_slice(&tri_verts);
                            indices.push([base, base + 1, base + 2]);
                            tri_verts.clear();
                        }
                    }
                }
            }
        }

        Self::from_indexed(&vertices, &indices, None, Vec::new())
    }

    pub fn from_stl_file(path: impl AsRef<Path>, unit_scale: f32) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_stl_bytes(&bytes, unit_scale)
    }

    /// Parse a 3MF archive (`3D/3dmodel.model`), honoring its `unit` attribute and preserving
    /// object names as `FeatureRegion`s.
    pub fn from_3mf_bytes(bytes: &[u8]) -> Result<Self> {
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes))
            .map_err(|e| BlocksError::InvalidMesh(format!("invalid 3MF zip: {e}")))?;
        let mut xml = String::new();
        let mut found = false;
        for i in 0..archive.len() {
            let mut file = archive
                .by_index(i)
                .map_err(|e| BlocksError::InvalidMesh(format!("3MF entry error: {e}")))?;
            if file.name().to_ascii_lowercase().ends_with(".model") {
                file.read_to_string(&mut xml)?;
                found = true;
                break;
            }
        }
        if !found {
            return Err(BlocksError::InvalidMesh(
                "3MF archive missing .model XML".into(),
            ));
        }

        let unit_scale = match extract_attr(&xml, "unit").as_deref() {
            Some("micron") => 1e-6,
            Some("millimeter") | None => 1e-3,
            Some("centimeter") => 1e-2,
            Some("inch") => 0.0254,
            Some("foot") => 0.3048,
            Some("meter") => 1.0,
            _ => 1e-3,
        };

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut tri_regions = Vec::new();
        let mut regions = Vec::new();
        let mut next_region_id: u16 = 1;

        let mut pos = 0;
        while let Some(obj_start) = xml[pos..].find("<object") {
            let abs_start = pos + obj_start;
            let Some(obj_end_rel) = xml[abs_start..].find("</object>") else {
                break;
            };
            let obj_xml = &xml[abs_start..abs_start + obj_end_rel];
            pos = abs_start + obj_end_rel + "</object>".len();

            let obj_name = extract_attr(obj_xml, "name")
                .or_else(|| extract_attr(obj_xml, "id"))
                .unwrap_or_else(|| format!("object_{next_region_id}"));
            let region_id = next_region_id;
            next_region_id = next_region_id.saturating_add(1);

            let v_base = vertices.len() as u32;
            let mut cursor = 0;
            while let Some(vs) = obj_xml[cursor..].find("<vertex") {
                let s = cursor + vs;
                let Some(end) = obj_xml[s..].find('>') else {
                    break;
                };
                let tag = &obj_xml[s..s + end];
                cursor = s + end + 1;
                if let (Some(x), Some(y), Some(z)) = (
                    extract_attr(tag, "x").and_then(|v| v.parse::<f32>().ok()),
                    extract_attr(tag, "y").and_then(|v| v.parse::<f32>().ok()),
                    extract_attr(tag, "z").and_then(|v| v.parse::<f32>().ok()),
                ) {
                    vertices.push([x * unit_scale, y * unit_scale, z * unit_scale]);
                }
            }

            let mut obj_tris = 0usize;
            cursor = 0;
            while let Some(ts) = obj_xml[cursor..].find("<triangle") {
                let s = cursor + ts;
                let Some(end) = obj_xml[s..].find('>') else {
                    break;
                };
                let tag = &obj_xml[s..s + end];
                cursor = s + end + 1;
                if let (Some(v1), Some(v2), Some(v3)) = (
                    extract_attr(tag, "v1").and_then(|v| v.parse::<u32>().ok()),
                    extract_attr(tag, "v2").and_then(|v| v.parse::<u32>().ok()),
                    extract_attr(tag, "v3").and_then(|v| v.parse::<u32>().ok()),
                ) {
                    indices.push([v_base + v1, v_base + v2, v_base + v3]);
                    tri_regions.push(region_id);
                    obj_tris += 1;
                }
            }

            if obj_tris > 0 {
                regions.push(FeatureRegion {
                    id: region_id,
                    name: obj_name,
                    entity_ref: None,
                });
            }
        }

        Self::from_indexed(&vertices, &indices, Some(&tri_regions), regions)
    }

    pub fn from_3mf_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_3mf_bytes(&bytes)
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Returns `(unsigned_dist, closest_point, closest_tri_index)`.
    fn closest_triangle(&self, p: [f32; 3]) -> (f32, [f32; 3], usize) {
        let mut best_d2 = f32::INFINITY;
        let mut best_pt = [0.0f32; 3];
        let mut best_idx = 0usize;

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.bounds.distance_sq_to_point(p) >= best_d2 {
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for idx in start..end {
                    let tri = &self.tris[idx];
                    let cp = closest_point_on_triangle(p, tri.a, tri.b, tri.c);
                    let d = sub3(p, cp);
                    let d2 = dot3(d, d);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = cp;
                        best_idx = idx;
                    }
                }
            } else {
                let c0 = node.first;
                let c1 = node.first + 1;
                let d0 = self.nodes[c0 as usize].bounds.distance_sq_to_point(p);
                let d1 = self.nodes[c1 as usize].bounds.distance_sq_to_point(p);
                if d0 < d1 {
                    if d1 < best_d2 {
                        stack[sp] = c1;
                        sp += 1;
                    }
                    if d0 < best_d2 {
                        stack[sp] = c0;
                        sp += 1;
                    }
                } else {
                    if d0 < best_d2 {
                        stack[sp] = c0;
                        sp += 1;
                    }
                    if d1 < best_d2 {
                        stack[sp] = c1;
                        sp += 1;
                    }
                }
            }
        }
        (best_d2.sqrt(), best_pt, best_idx)
    }

    /// True if any triangle AABB intersects `query`.
    fn any_triangle_intersects(&self, query: Aabb) -> bool {
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !node.bounds.intersects(&query) {
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for tri in &self.tris[start..end] {
                    if tri.bounds.intersects(&query) {
                        return true;
                    }
                }
            } else {
                stack[sp] = node.first;
                stack[sp + 1] = node.first + 1;
                sp += 2;
            }
        }
        false
    }

    /// Generalized winding number `w(p)` (≈ 1 inside solid, ≈ 0 outside) with BVH dipole acceleration
    /// (Barill et al. 2018): exact solid angle near the surface, O(1) dipole far away!
    fn winding_number(&self, p: [f32; 3]) -> f32 {
        const BETA_SQ: f32 = 4.0; // far-field opening threshold (beta = 2.0)
        let mut total_omega = 0.0f64;
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let r = sub3(node.dipole_center, p);
            let r2 = dot3(r, r);
            if node.count == 0 && r2 > BETA_SQ * node.dipole_radius_sq && r2 > 1e-12 {
                // Far-field solid angle dipole: (A * n) . (c - p) / |c - p|^3
                let r_len = (r2 as f64).sqrt();
                let num = dot3(node.dipole_area_normal, r) as f64;
                total_omega += num / (r_len * r_len * r_len);
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for tri in &self.tris[start..end] {
                    total_omega += triangle_solid_angle(p, tri.a, tri.b, tri.c);
                }
            } else {
                stack[sp] = node.first;
                stack[sp + 1] = node.first + 1;
                sp += 2;
            }
        }
        (total_omega / (4.0 * std::f64::consts::PI)) as f32
    }
}

impl GeometrySource for MeshSource {
    fn bounds(&self) -> Aabb {
        self.bounds
    }

    fn content_hash(&self) -> u64 {
        self.hash
    }

    fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
        let query = aabb.padded(margin);
        if !query.intersects(&self.bounds) {
            return IntervalClass::CompletelyOutside;
        }
        if self.any_triangle_intersects(query) {
            return IntervalClass::Intersecting;
        }
        // No triangle intersects the padded box, so the entire box lies strictly on one side.
        // One generalized winding-number query at the center decides the whole brick!
        if self.winding_number(aabb.center()) > 0.5 {
            IntervalClass::CompletelyInside
        } else {
            IntervalClass::CompletelyOutside
        }
    }

    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        debug_assert_eq!(points.len(), out_phi.len());
        for (i, &p) in points.iter().enumerate() {
            let (dist, _, _) = self.closest_triangle(p);
            let sign = if self.winding_number(p) > 0.5 { -1.0 } else { 1.0 };
            out_phi[i] = sign * dist;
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
        for (i, &p) in points.iter().enumerate() {
            let (dist, cp, tri_idx) = self.closest_triangle(p);
            let inside = self.winding_number(p) > 0.5;
            out_phi[i] = if inside { -dist } else { dist };
            // Use exact direction from surface point when away from surface, else triangle normal.
            let diff = sub3(p, cp);
            let diff_len = len3(diff);
            if diff_len > 1e-7 {
                let s = if inside { -1.0 / diff_len } else { 1.0 / diff_len };
                out_normals[i] = [diff[0] * s, diff[1] * s, diff[2] * s];
            } else {
                out_normals[i] = self.tris[tri_idx].normal;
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
        _voxel_size: f32,
        out_tags: &mut [u16],
    ) {
        debug_assert_eq!(points.len(), out_tags.len());
        for (i, &p) in points.iter().enumerate() {
            let (_, _, tri_idx) = self.closest_triangle(p);
            out_tags[i] = self.tris[tri_idx].region_id;
        }
    }
}

fn build_bvh(tris: &mut [Tri], nodes: &mut Vec<BvhNode>, start: usize, end: usize) -> u32 {
    let node_idx = nodes.len() as u32;
    let mut bounds = Aabb::EMPTY;
    let mut centroid_bounds = Aabb::EMPTY;
    let mut area_sum = 0.0f32;
    let mut weighted_center = [0.0f32; 3];
    let mut area_normal = [0.0f32; 3];

    for t in &tris[start..end] {
        bounds = bounds.union(&t.bounds);
        centroid_bounds.expand_point(t.centroid);
        let area_vec = cross3(sub3(t.b, t.a), sub3(t.c, t.a));
        let half_area_vec = [0.5 * area_vec[0], 0.5 * area_vec[1], 0.5 * area_vec[2]];
        let area = len3(half_area_vec);
        area_sum += area;
        for k in 0..3 {
            weighted_center[k] += t.centroid[k] * area;
            area_normal[k] += half_area_vec[k];
        }
    }

    let dipole_center = if area_sum > 1e-18 {
        [
            weighted_center[0] / area_sum,
            weighted_center[1] / area_sum,
            weighted_center[2] / area_sum,
        ]
    } else {
        bounds.center()
    };
    let mut max_r2 = 0.0f32;
    for t in &tris[start..end] {
        for v in [t.a, t.b, t.c] {
            let d = sub3(v, dipole_center);
            max_r2 = max_r2.max(dot3(d, d));
        }
    }

    nodes.push(BvhNode {
        bounds,
        first: start as u32,
        count: (end - start) as u32,
        dipole_center,
        dipole_area_normal: area_normal,
        dipole_radius_sq: max_r2,
    });

    const LEAF_SIZE: usize = 8;
    if end - start <= LEAF_SIZE {
        return node_idx;
    }

    let ext = centroid_bounds.size();
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    let mid = (start + end) / 2;
    tris[start..end].select_nth_unstable_by(mid - start, |x, y| {
        x.centroid[axis].total_cmp(&y.centroid[axis])
    });

    let left = nodes.len() as u32;
    // Reserve two contiguous child slots so `first` and `first + 1` hold left/right.
    let placeholder = BvhNode {
        bounds: Aabb::EMPTY,
        first: 0,
        count: 0,
        dipole_center: [0.0; 3],
        dipole_area_normal: [0.0; 3],
        dipole_radius_sq: 0.0,
    };
    nodes.push(placeholder.clone());
    nodes.push(placeholder);
    nodes[node_idx as usize].first = left;
    nodes[node_idx as usize].count = 0;

    build_bvh_into(tris, nodes, left as usize, start, mid);
    build_bvh_into(tris, nodes, (left + 1) as usize, mid, end);
    node_idx
}

fn build_bvh_into(
    tris: &mut [Tri],
    nodes: &mut Vec<BvhNode>,
    slot: usize,
    start: usize,
    end: usize,
) {
    let mut bounds = Aabb::EMPTY;
    let mut centroid_bounds = Aabb::EMPTY;
    let mut area_sum = 0.0f32;
    let mut weighted_center = [0.0f32; 3];
    let mut area_normal = [0.0f32; 3];

    for t in &tris[start..end] {
        bounds = bounds.union(&t.bounds);
        centroid_bounds.expand_point(t.centroid);
        let area_vec = cross3(sub3(t.b, t.a), sub3(t.c, t.a));
        let half_area_vec = [0.5 * area_vec[0], 0.5 * area_vec[1], 0.5 * area_vec[2]];
        let area = len3(half_area_vec);
        area_sum += area;
        for k in 0..3 {
            weighted_center[k] += t.centroid[k] * area;
            area_normal[k] += half_area_vec[k];
        }
    }

    let dipole_center = if area_sum > 1e-18 {
        [
            weighted_center[0] / area_sum,
            weighted_center[1] / area_sum,
            weighted_center[2] / area_sum,
        ]
    } else {
        bounds.center()
    };
    let mut max_r2 = 0.0f32;
    for t in &tris[start..end] {
        for v in [t.a, t.b, t.c] {
            let d = sub3(v, dipole_center);
            max_r2 = max_r2.max(dot3(d, d));
        }
    }

    nodes[slot] = BvhNode {
        bounds,
        first: start as u32,
        count: (end - start) as u32,
        dipole_center,
        dipole_area_normal: area_normal,
        dipole_radius_sq: max_r2,
    };

    const LEAF_SIZE: usize = 8;
    if end - start <= LEAF_SIZE {
        return;
    }

    let ext = centroid_bounds.size();
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    let mid = (start + end) / 2;
    tris[start..end].select_nth_unstable_by(mid - start, |x, y| {
        x.centroid[axis].total_cmp(&y.centroid[axis])
    });

    let left = nodes.len() as u32;
    let placeholder = BvhNode {
        bounds: Aabb::EMPTY,
        first: 0,
        count: 0,
        dipole_center: [0.0; 3],
        dipole_area_normal: [0.0; 3],
        dipole_radius_sq: 0.0,
    };
    nodes.push(placeholder.clone());
    nodes.push(placeholder);
    nodes[slot].first = left;
    nodes[slot].count = 0;

    build_bvh_into(tris, nodes, left as usize, start, mid);
    build_bvh_into(tris, nodes, (left + 1) as usize, mid, end);
}

/// Van Oosterom & Strackee (1983) exact signed solid angle of triangle `(a, b, c)` seen from `p`.
#[inline]
fn triangle_solid_angle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f64 {
    let va = [
        (a[0] - p[0]) as f64,
        (a[1] - p[1]) as f64,
        (a[2] - p[2]) as f64,
    ];
    let vb = [
        (b[0] - p[0]) as f64,
        (b[1] - p[1]) as f64,
        (b[2] - p[2]) as f64,
    ];
    let vc = [
        (c[0] - p[0]) as f64,
        (c[1] - p[1]) as f64,
        (c[2] - p[2]) as f64,
    ];
    let la = (va[0] * va[0] + va[1] * va[1] + va[2] * va[2]).sqrt();
    let lb = (vb[0] * vb[0] + vb[1] * vb[1] + vb[2] * vb[2]).sqrt();
    let lc = (vc[0] * vc[0] + vc[1] * vc[1] + vc[2] * vc[2]).sqrt();
    if la < 1e-14 || lb < 1e-14 || lc < 1e-14 {
        return 0.0;
    }
    let det = va[0] * (vb[1] * vc[2] - vb[2] * vc[1])
        + va[1] * (vb[2] * vc[0] - vb[0] * vc[2])
        + va[2] * (vb[0] * vc[1] - vb[1] * vc[0]);
    let dab = va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2];
    let dbc = vb[0] * vc[0] + vb[1] * vc[1] + vb[2] * vc[2];
    let dca = vc[0] * va[0] + vc[1] * va[1] + vc[2] * va[2];
    let denom = la * lb * lc + dab * lc + dbc * la + dca * lb;
    2.0 * det.atan2(denom)
}

/// Ericson's Voronoi-region exact closest point on triangle `(a, b, c)` to point `p`.
#[inline]
fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [
            b[0] + w * (c[0] - b[0]),
            b[1] + w * (c[1] - b[1]),
            b[2] + w * (c[2] - b[2]),
        ];
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ]
}

fn extract_attr(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')?;
    Some(tag[start..start + end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn ascii_and_binary_stl_roundtrip() {
        let box_mesh = MeshSource::unit_box_tagged([0.0, 0.0, 0.0], [0.02, 0.01, 0.01]);
        // Build ASCII STL in mm (unit_scale = 1e-3)
        let mut ascii = String::from("solid box\n");
        for t in &box_mesh.tris {
            ascii.push_str(&format!(
                "facet normal {} {} {}\n outer loop\n  vertex {} {} {}\n  vertex {} {} {}\n  vertex {} {} {}\n endloop\nendfacet\n",
                t.normal[0], t.normal[1], t.normal[2],
                t.a[0] * 1000.0, t.a[1] * 1000.0, t.a[2] * 1000.0,
                t.b[0] * 1000.0, t.b[1] * 1000.0, t.b[2] * 1000.0,
                t.c[0] * 1000.0, t.c[1] * 1000.0, t.c[2] * 1000.0,
            ));
        }
        ascii.push_str("endsolid box\n");
        let from_ascii = MeshSource::from_stl_bytes(ascii.as_bytes(), 1e-3).unwrap();
        assert_eq!(from_ascii.triangle_count(), 12);
        assert!((from_ascii.bounds().max[0] - 0.02).abs() < 1e-5);

        // Build binary STL in metres
        let mut bin = vec![0u8; 80];
        bin.extend_from_slice(&(box_mesh.tris.len() as u32).to_le_bytes());
        for t in &box_mesh.tris {
            for v in [t.normal, t.a, t.b, t.c] {
                for comp in v {
                    bin.extend_from_slice(&comp.to_le_bytes());
                }
            }
            bin.extend_from_slice(&0u16.to_le_bytes());
        }
        let from_bin = MeshSource::from_stl_bytes(&bin, 1.0).unwrap();
        assert_eq!(from_bin.triangle_count(), 12);
        let mut phi = [0.0f32; 2];
        from_bin.eval_sdf_batch(&[[0.01, 0.005, 0.005], [0.05, 0.005, 0.005]], &mut phi);
        assert!(phi[0] < 0.0, "center should be inside: {}", phi[0]);
        assert!(phi[1] > 0.0, "exterior should be outside: {}", phi[1]);
    }

    #[test]
    fn threemf_parser_preserves_units_and_object_regions() {
        let model_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter">
  <resources>
    <object id="1" name="bracket_body" type="model">
      <mesh>
        <vertices>
          <vertex x="0" y="0" z="0"/>
          <vertex x="20" y="0" z="0"/>
          <vertex x="20" y="10" z="0"/>
          <vertex x="0" y="10" z="0"/>
          <vertex x="0" y="0" z="10"/>
          <vertex x="20" y="0" z="10"/>
          <vertex x="20" y="10" z="10"/>
          <vertex x="0" y="10" z="10"/>
        </vertices>
        <triangles>
          <triangle v1="0" v2="3" v3="2"/><triangle v1="0" v2="2" v3="1"/>
          <triangle v1="4" v2="5" v3="6"/><triangle v1="4" v2="6" v3="7"/>
          <triangle v1="0" v2="1" v3="5"/><triangle v1="0" v2="5" v3="4"/>
          <triangle v1="3" v2="7" v3="6"/><triangle v1="3" v2="6" v3="2"/>
          <triangle v1="0" v2="4" v3="7"/><triangle v1="0" v2="7" v3="3"/>
          <triangle v1="1" v2="2" v3="6"/><triangle v1="1" v2="6" v3="5"/>
        </triangles>
      </mesh>
    </object>
  </resources>
</model>"#;
        let mut buf = Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            let opts = zip::write::SimpleFileOptions::default();
            z.start_file("3D/3dmodel.model", opts).unwrap();
            z.write_all(model_xml.as_bytes()).unwrap();
            z.finish().unwrap();
        }
        let mesh = MeshSource::from_3mf_bytes(&buf.into_inner()).unwrap();
        assert_eq!(mesh.triangle_count(), 12);
        assert_eq!(mesh.feature_regions().len(), 1);
        assert_eq!(mesh.feature_regions()[0].name, "bracket_body");
        assert!((mesh.bounds().max[0] - 0.02).abs() < 1e-6);
    }
}
