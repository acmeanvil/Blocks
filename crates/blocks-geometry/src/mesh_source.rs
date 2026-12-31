//! Explicit & faceted Mesh-to-SDF backend (`Sprint` face-tagged indexed meshes, STL, and 3MF).
//!
//! Uses a flat BVH for `O(log T)` closest-triangle distance + `region_id` queries and the exact
//! Van Oosterom & Strackee solid-angle generalized winding number for robust inside/outside signs.

use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::path::Path;

use blocks_core::math::{cross3, dot3, len3, normalize3, sub3};
use blocks_core::{Aabb, BlocksError, DOMAIN_FACE_NAMES, FeatureRegion, PhysicsFlag, Result};
use rayon::prelude::*;

/// Largest mesh file (STL or 3MF archive) that is read [bytes].
pub const MAX_MESH_FILE_BYTES: usize = 256 * 1024 * 1024;
/// Largest number of triangles a mesh source may hold.
pub const MAX_MESH_TRIANGLES: usize = 4_000_000;
/// Largest decompressed 3MF model XML that is read [bytes] (zip-bomb guard).
pub const MAX_3MF_MODEL_BYTES: usize = 512 * 1024 * 1024;
/// Warning flag: the mesh has open or inconsistently wound edges.
pub const FLAG_MESH_NOT_WATERTIGHT: &str = "mesh_not_watertight";
/// Warning flag: the part is larger than 100 m or smaller than 0.1 mm (likely a unit mistake).
pub const FLAG_GEOMETRY_SCALE_IMPLAUSIBLE: &str = "geometry_scale_implausible";
/// Largest plausible part extent [m].
const MAX_PLAUSIBLE_EXTENT_M: f32 = 100.0;
/// Smallest plausible part extent [m].
const MIN_PLAUSIBLE_EXTENT_M: f32 = 1e-4;
/// Boundary voxels within this many voxel sizes of a bounding-box face are tagged with that
/// face's selector (the same rule `FidgetSource` applies to feature SDFs).
const SELECTOR_TOLERANCE_VOXELS: f32 = 0.75;
/// Smallest cosine between the surface normal and a selector's outward direction (the same
/// value as `FEATURE_TAG_MIN_ALIGNMENT`).
const SELECTOR_MIN_ALIGNMENT: f32 = crate::fidget_source::FEATURE_TAG_MIN_ALIGNMENT;

use crate::{GeometrySource, IntervalClass, RegionSection, SectionSurvey, fnv1a_hash};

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
    /// Findings from ingestion that do not prevent a solve (see `ingestion_flags`).
    flags: Vec<PhysicsFlag>,
    /// Region id of the `x_min` bounding-box selector (the other five follow in
    /// `DOMAIN_FACE_NAMES` order), when selectors were added.
    bbox_selector_base: Option<u16>,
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
            return Err(BlocksError::InvalidMesh(
                "mesh contains zero triangles".into(),
            ));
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

        if indices.len() > MAX_MESH_TRIANGLES {
            return Err(BlocksError::InvalidMesh(format!(
                "mesh has {} triangles; the limit is {MAX_MESH_TRIANGLES}",
                indices.len()
            )));
        }
        if let Some(i) = vertices
            .iter()
            .position(|v| v.iter().any(|c| !c.is_finite()))
        {
            return Err(BlocksError::InvalidMesh(format!(
                "vertex {i} is not finite: {:?}",
                vertices[i]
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

        // Orientation (N-13): the sign of the enclosed volume decides inside/outside for the
        // winding number, so an inward-wound mesh would silently mesh as empty space.
        let centre = bounds.center();
        let mut volume6 = 0.0f64;
        for t in &tris {
            let d = |v: [f32; 3]| {
                [
                    (v[0] - centre[0]) as f64,
                    (v[1] - centre[1]) as f64,
                    (v[2] - centre[2]) as f64,
                ]
            };
            let (a, b, c) = (d(t.a), d(t.b), d(t.c));
            volume6 += a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
        }
        let volume_m3 = volume6 / 6.0;
        let size = bounds.size();
        let box_volume = size[0] as f64 * size[1] as f64 * size[2] as f64;
        if !volume_m3.is_finite() {
            return Err(BlocksError::InvalidMesh(
                "the enclosed volume of the mesh is not finite".into(),
            ));
        }
        if volume_m3 < -1e-9 * box_volume {
            return Err(BlocksError::InvalidMesh(format!(
                "the mesh is wound inward (signed volume {volume_m3:.6e} m^3 is negative): its triangles face into the body, so it would be read as empty space. Flip the triangle winding so the normals point outward."
            )));
        }
        if volume_m3 <= 1e-9 * box_volume {
            return Err(BlocksError::InvalidMesh(format!(
                "the mesh encloses no volume (signed volume {volume_m3:.6e} m^3): it is an open sheet or its triangles are wound inconsistently"
            )));
        }

        let mut flags = Vec::new();
        let unmatched = count_unmatched_edges(vertices, indices, bounds);
        if unmatched > 0 {
            flags.push(PhysicsFlag::warning(
                FLAG_MESH_NOT_WATERTIGHT,
                format!(
                    "The mesh is not watertight: {unmatched} triangle edges have no oppositely wound partner (holes, T-junctions or flipped triangles). Inside/outside is still decided by the generalized winding number, but geometry near the gaps is approximate."
                ),
            ));
        }
        let extent = bounds.max_extent();
        if extent > MAX_PLAUSIBLE_EXTENT_M || extent < MIN_PLAUSIBLE_EXTENT_M {
            flags.push(PhysicsFlag::warning(
                FLAG_GEOMETRY_SCALE_IMPLAUSIBLE,
                format!(
                    "The part's largest extent is {extent:.4e} m, outside the plausible range {MIN_PLAUSIBLE_EXTENT_M} m to {MAX_PLAUSIBLE_EXTENT_M} m. Check the length unit of the file (for a millimetre STL use unit_scale = 0.001)."
                ),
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
            flags,
            bbox_selector_base: None,
        })
    }

    /// Add six bounding-box face selectors named `x_min`, `x_max`, `y_min`, `y_max`, `z_min`,
    /// `z_max` as regions, so a mesh without named faces (STL, 3MF) can still be constrained
    /// and loaded. A boundary voxel within 0.75 voxel of a face of the mesh's true bounding
    /// box, on a surface facing that way (within about 45 degrees), is tagged with that face's
    /// selector; elsewhere the triangle's own region is kept.
    ///
    /// Errors when the mesh already has a region with one of those names.
    pub fn with_bbox_face_selectors(mut self) -> Result<Self> {
        if self.bbox_selector_base.is_some() {
            return Ok(self);
        }
        if let Some(r) = self
            .regions
            .iter()
            .find(|r| DOMAIN_FACE_NAMES.contains(&r.name.as_str()))
        {
            return Err(BlocksError::InvalidMesh(format!(
                "cannot add bounding-box face selectors: the mesh already has a region named '{}'",
                r.name
            )));
        }
        let max_id = self.regions.iter().map(|r| r.id).max().unwrap_or(0);
        let base = max_id
            .checked_add(1)
            .filter(|b| b.checked_add(5).is_some())
            .ok_or_else(|| {
                BlocksError::InvalidMesh(
                    "cannot add bounding-box face selectors: region ids are exhausted".into(),
                )
            })?;
        for (k, name) in DOMAIN_FACE_NAMES.iter().enumerate() {
            self.regions.push(FeatureRegion {
                id: base + k as u16,
                name: (*name).to_string(),
                entity_ref: None,
            });
        }
        self.bbox_selector_base = Some(base);
        // Tagging changed, so cached grids of the plain mesh must not be reused.
        self.hash = fnv1a_hash(
            &[
                self.hash.to_le_bytes().as_slice(),
                b"bbox_face_selectors".as_slice(),
            ]
            .concat(),
        );
        Ok(self)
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
            [0, 3, 2],
            [0, 2, 1], // -Z (id 1)
            [4, 5, 6],
            [4, 6, 7], // +Z (id 2)
            [0, 1, 5],
            [0, 5, 4], // -Y (id 3)
            [3, 7, 6],
            [3, 6, 2], // +Y (id 4)
            [0, 4, 7],
            [0, 7, 3], // -X (id 5)
            [1, 2, 6],
            [1, 6, 5], // +X (id 6)
        ];
        let tri_regions = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6];
        let regions = vec![
            FeatureRegion {
                id: 1,
                name: "z_min".into(),
                entity_ref: Some("b1:F01".into()),
            },
            FeatureRegion {
                id: 2,
                name: "z_max".into(),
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
                name: "x_min".into(),
                entity_ref: Some("b1:F05".into()),
            },
            FeatureRegion {
                id: 6,
                name: "x_max".into(),
                entity_ref: Some("b1:F06".into()),
            },
        ];
        Self::from_indexed(&verts, &indices, Some(&tri_regions), regions).expect("valid box mesh")
    }

    /// Parse binary or ASCII STL bytes into a `MeshSource`, scaling coordinates by `unit_scale`
    /// (e.g. `1e-3` to convert mm STLs into SI metres). An STL carries no named faces; call
    /// [`MeshSource::with_bbox_face_selectors`] to get `x_min` ... `z_max` regions.
    ///
    /// Nothing is skipped: an unparsable or incomplete vertex is an error.
    pub fn from_stl_bytes(bytes: &[u8], unit_scale: f32) -> Result<Self> {
        if !(unit_scale.is_finite() && unit_scale > 0.0) {
            return Err(BlocksError::InvalidMesh(format!(
                "STL unit_scale = {unit_scale} must be finite and > 0"
            )));
        }
        if bytes.len() > MAX_MESH_FILE_BYTES {
            return Err(BlocksError::InvalidMesh(format!(
                "STL data is {} bytes; the limit is {MAX_MESH_FILE_BYTES} bytes",
                bytes.len()
            )));
        }
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        // Detect binary STL: 80-byte header + u32 triangle count + 50 bytes per triangle.
        let binary_count = (bytes.len() >= 84)
            .then(|| u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize)
            .filter(|n| n.checked_mul(50).and_then(|b| b.checked_add(84)) == Some(bytes.len()));

        if let Some(tri_count) = binary_count {
            if tri_count > MAX_MESH_TRIANGLES {
                return Err(BlocksError::InvalidMesh(format!(
                    "STL has {tri_count} triangles; the limit is {MAX_MESH_TRIANGLES}"
                )));
            }
            vertices.reserve(tri_count * 3);
            indices.reserve(tri_count);
            let f =
                |o: usize| f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            for t in 0..tri_count {
                let off = 84 + t * 50 + 12; // skip 12-byte normal
                let base = vertices.len() as u32;
                for v in 0..3 {
                    let vo = off + v * 12;
                    let raw = [f(vo), f(vo + 4), f(vo + 8)];
                    if raw.iter().any(|c| !c.is_finite()) {
                        return Err(BlocksError::InvalidMesh(format!(
                            "binary STL triangle {t} vertex {v} is not finite: {raw:?}"
                        )));
                    }
                    vertices.push([
                        raw[0] * unit_scale,
                        raw[1] * unit_scale,
                        raw[2] * unit_scale,
                    ]);
                }
                indices.push([base, base + 1, base + 2]);
            }
        } else {
            let text = std::str::from_utf8(bytes).map_err(|e| {
                BlocksError::InvalidMesh(format!(
                    "the data is neither a well-formed binary STL (length does not match its triangle count) nor ASCII STL text: {e}"
                ))
            })?;
            let mut tri_verts: Vec<[f32; 3]> = Vec::with_capacity(3);
            for (line_no, line) in text.lines().enumerate() {
                let trimmed = line.trim();
                let Some(rest) = trimmed.strip_prefix("vertex") else {
                    if trimmed.starts_with("endloop") && !tri_verts.is_empty() {
                        return Err(BlocksError::InvalidMesh(format!(
                            "ASCII STL line {}: a facet has {} vertices, expected 3",
                            line_no + 1,
                            tri_verts.len()
                        )));
                    }
                    continue;
                };
                let mut coords = [0.0f32; 3];
                let mut n = 0usize;
                for tok in rest.split_whitespace() {
                    let val = tok.parse::<f32>().ok().filter(|v| v.is_finite());
                    match (val, n < 3) {
                        (Some(v), true) => {
                            coords[n] = v;
                            n += 1;
                        }
                        _ => {
                            return Err(BlocksError::InvalidMesh(format!(
                                "ASCII STL line {}: cannot read vertex '{trimmed}'",
                                line_no + 1
                            )));
                        }
                    }
                }
                if n != 3 {
                    return Err(BlocksError::InvalidMesh(format!(
                        "ASCII STL line {}: vertex has {n} coordinates, expected 3",
                        line_no + 1
                    )));
                }
                tri_verts.push([
                    coords[0] * unit_scale,
                    coords[1] * unit_scale,
                    coords[2] * unit_scale,
                ]);
                if tri_verts.len() == 3 {
                    if indices.len() >= MAX_MESH_TRIANGLES {
                        return Err(BlocksError::InvalidMesh(format!(
                            "STL has more than {MAX_MESH_TRIANGLES} triangles"
                        )));
                    }
                    let base = vertices.len() as u32;
                    vertices.extend_from_slice(&tri_verts);
                    indices.push([base, base + 1, base + 2]);
                    tri_verts.clear();
                }
            }
            if !tri_verts.is_empty() {
                return Err(BlocksError::InvalidMesh(format!(
                    "ASCII STL ends inside a facet ({} of 3 vertices read)",
                    tri_verts.len()
                )));
            }
        }

        Self::from_indexed(&vertices, &indices, None, Vec::new())
    }

    pub fn from_stl_file(path: impl AsRef<Path>, unit_scale: f32) -> Result<Self> {
        let bytes = read_capped(path.as_ref())?;
        Self::from_stl_bytes(&bytes, unit_scale)
    }

    /// Parse a 3MF archive (`3D/3dmodel.model`), honoring its `unit` attribute, applying the
    /// `transform` of every build item, and preserving object names as `FeatureRegion`s.
    ///
    /// Refused with a specific error rather than read wrongly: an archive or model XML over
    /// the size caps, objects built from `<components>`, an unknown unit, and any vertex or
    /// triangle that cannot be parsed.
    pub fn from_3mf_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_MESH_FILE_BYTES {
            return Err(BlocksError::InvalidMesh(format!(
                "3MF archive is {} bytes; the limit is {MAX_MESH_FILE_BYTES} bytes",
                bytes.len()
            )));
        }
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes))
            .map_err(|e| BlocksError::InvalidMesh(format!("invalid 3MF zip: {e}")))?;
        let mut xml = String::new();
        let mut found = false;
        for i in 0..archive.len() {
            let file = archive
                .by_index(i)
                .map_err(|e| BlocksError::InvalidMesh(format!("3MF entry error: {e}")))?;
            let name = file
                .name()
                .map_err(|e| BlocksError::InvalidMesh(format!("3MF entry name error: {e}")))?
                .to_ascii_lowercase();
            if name.ends_with(".model") {
                // The declared size is attacker-controlled; cap what is actually inflated.
                let mut limited = file.take(MAX_3MF_MODEL_BYTES as u64 + 1);
                let mut raw = Vec::new();
                limited.read_to_end(&mut raw)?;
                if raw.len() > MAX_3MF_MODEL_BYTES {
                    return Err(BlocksError::InvalidMesh(format!(
                        "3MF model XML decompresses to more than {MAX_3MF_MODEL_BYTES} bytes; refusing to read it"
                    )));
                }
                xml = String::from_utf8(raw).map_err(|e| {
                    BlocksError::InvalidMesh(format!("3MF model XML is not UTF-8: {e}"))
                })?;
                found = true;
                break;
            }
        }
        if !found {
            return Err(BlocksError::InvalidMesh(
                "3MF archive missing .model XML".into(),
            ));
        }
        Self::from_3mf_model_xml(&xml)
    }

    fn from_3mf_model_xml(xml: &str) -> Result<Self> {
        let model_tag = xml
            .find("<model")
            .and_then(|s| xml[s..].find('>').map(|e| &xml[s..s + e]))
            .ok_or_else(|| {
                BlocksError::InvalidMesh("3MF model XML has no <model> element".into())
            })?;
        let unit_scale: f32 = match extract_attr(model_tag, "unit").as_deref() {
            Some("micron") => 1e-6,
            Some("millimeter") | None => 1e-3,
            Some("centimeter") => 1e-2,
            Some("inch") => 0.0254,
            Some("foot") => 0.3048,
            Some("meter") => 1.0,
            Some(other) => {
                return Err(BlocksError::InvalidMesh(format!(
                    "3MF model has unknown unit '{other}'"
                )));
            }
        };

        struct Object {
            id: String,
            name: String,
            vertices: Vec<[f32; 3]>,
            triangles: Vec<[u32; 3]>,
        }
        let num = |tag: &str, key: &str, what: &str| -> Result<f32> {
            extract_attr(tag, key)
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    BlocksError::InvalidMesh(format!(
                        "3MF {what}: attribute '{key}' is missing or not a finite number in '{tag}'"
                    ))
                })
        };
        let idx = |tag: &str, key: &str, n_verts: usize| -> Result<u32> {
            extract_attr(tag, key)
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|&v| (v as usize) < n_verts)
                .ok_or_else(|| {
                    BlocksError::InvalidMesh(format!(
                        "3MF triangle: attribute '{key}' is missing, not an index, or out of range in '{tag}'"
                    ))
                })
        };

        let mut objects: Vec<Object> = Vec::new();
        let mut total_tris = 0usize;
        let mut pos = 0;
        while let Some(obj_start) = xml[pos..].find("<object") {
            let abs_start = pos + obj_start;
            let Some(obj_end_rel) = xml[abs_start..].find("</object>") else {
                return Err(BlocksError::InvalidMesh(
                    "3MF model XML has an unterminated <object>".into(),
                ));
            };
            let obj_xml = &xml[abs_start..abs_start + obj_end_rel];
            pos = abs_start + obj_end_rel + "</object>".len();
            let head_end = obj_xml.find('>').unwrap_or(obj_xml.len());
            let head = &obj_xml[..head_end];
            let id = extract_attr(head, "id").ok_or_else(|| {
                BlocksError::InvalidMesh("3MF object without an id attribute".into())
            })?;
            if obj_xml.contains("<components") {
                return Err(BlocksError::InvalidMesh(format!(
                    "3MF object '{id}' is assembled from <components>, which is not supported; export the model as plain meshes"
                )));
            }
            let name = extract_attr(head, "name").unwrap_or_else(|| format!("object_{id}"));

            let mut vertices = Vec::new();
            let mut cursor = head_end;
            while let Some(vs) = obj_xml[cursor..].find("<vertex") {
                let s0 = cursor + vs;
                let Some(end) = obj_xml[s0..].find('>') else {
                    return Err(BlocksError::InvalidMesh(
                        "3MF model XML has an unterminated <vertex>".into(),
                    ));
                };
                let tag = &obj_xml[s0..s0 + end];
                cursor = s0 + end + 1;
                vertices.push([
                    num(tag, "x", "vertex")? * unit_scale,
                    num(tag, "y", "vertex")? * unit_scale,
                    num(tag, "z", "vertex")? * unit_scale,
                ]);
            }
            let mut triangles = Vec::new();
            cursor = head_end;
            while let Some(ts) = obj_xml[cursor..].find("<triangle") {
                let s0 = cursor + ts;
                let Some(end) = obj_xml[s0..].find('>') else {
                    return Err(BlocksError::InvalidMesh(
                        "3MF model XML has an unterminated <triangle>".into(),
                    ));
                };
                let tag = &obj_xml[s0..s0 + end];
                cursor = s0 + end + 1;
                if tag.starts_with("<triangles") {
                    continue;
                }
                triangles.push([
                    idx(tag, "v1", vertices.len())?,
                    idx(tag, "v2", vertices.len())?,
                    idx(tag, "v3", vertices.len())?,
                ]);
                total_tris += 1;
                if total_tris > MAX_MESH_TRIANGLES {
                    return Err(BlocksError::InvalidMesh(format!(
                        "3MF model has more than {MAX_MESH_TRIANGLES} triangles"
                    )));
                }
            }
            objects.push(Object {
                id,
                name,
                vertices,
                triangles,
            });
        }

        // Build items place objects; without a <build> section every object is used as is.
        const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let mut placements: Vec<(usize, [f32; 12])> = Vec::new();
        if let Some(bs) = xml.find("<build") {
            let build_xml = match xml[bs..].find("</build>") {
                Some(e) => &xml[bs..bs + e],
                None => &xml[bs..],
            };
            let mut cursor = 0;
            while let Some(is) = build_xml[cursor..].find("<item") {
                let s0 = cursor + is;
                let Some(end) = build_xml[s0..].find('>') else {
                    return Err(BlocksError::InvalidMesh(
                        "3MF model XML has an unterminated build <item>".into(),
                    ));
                };
                let tag = &build_xml[s0..s0 + end];
                cursor = s0 + end + 1;
                let oid = extract_attr(tag, "objectid").ok_or_else(|| {
                    BlocksError::InvalidMesh("3MF build item without objectid".into())
                })?;
                let obj_index = objects.iter().position(|o| o.id == oid).ok_or_else(|| {
                    BlocksError::InvalidMesh(format!(
                        "3MF build item refers to unknown object '{oid}'"
                    ))
                })?;
                let m = match extract_attr(tag, "transform") {
                    None => IDENTITY,
                    Some(text) => {
                        let vals: Vec<f32> = text
                            .split_whitespace()
                            .map(|t| t.parse::<f32>().ok().filter(|v| v.is_finite()))
                            .collect::<Option<Vec<f32>>>()
                            .filter(|v| v.len() == 12)
                            .ok_or_else(|| {
                                BlocksError::InvalidMesh(format!(
                                    "3MF build item transform '{text}' is not 12 finite numbers"
                                ))
                            })?;
                        let mut m = [0.0f32; 12];
                        m.copy_from_slice(&vals);
                        // Translation is in model units.
                        for t in &mut m[9..12] {
                            *t *= unit_scale;
                        }
                        m
                    }
                };
                placements.push((obj_index, m));
            }
        }
        if placements.is_empty() {
            placements = (0..objects.len()).map(|i| (i, IDENTITY)).collect();
        }

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut tri_regions = Vec::new();
        let mut regions: Vec<FeatureRegion> = Vec::new();
        let mut region_of_object: HashMap<usize, u16> = HashMap::new();
        for (obj_index, m) in placements {
            let obj = &objects[obj_index];
            if obj.triangles.is_empty() {
                continue;
            }
            if indices.len() + obj.triangles.len() > MAX_MESH_TRIANGLES {
                return Err(BlocksError::InvalidMesh(format!(
                    "3MF build has more than {MAX_MESH_TRIANGLES} triangles"
                )));
            }
            let region_id = match region_of_object.get(&obj_index) {
                Some(&r) => r,
                None => {
                    let r = u16::try_from(regions.len() + 1).map_err(|_| {
                        BlocksError::InvalidMesh("3MF model has too many objects".into())
                    })?;
                    regions.push(FeatureRegion {
                        id: r,
                        name: obj.name.clone(),
                        entity_ref: None,
                    });
                    region_of_object.insert(obj_index, r);
                    r
                }
            };
            // 3MF affine, row-vector convention: p' = p * M3x3 + t.
            let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
                + m[2] * (m[3] * m[7] - m[4] * m[6]);
            if det.abs() < 1e-12 {
                return Err(BlocksError::InvalidMesh(format!(
                    "3MF build item for object '{}' has a singular transform",
                    obj.id
                )));
            }
            let v_base = vertices.len() as u32;
            for v in &obj.vertices {
                vertices.push([
                    v[0] * m[0] + v[1] * m[3] + v[2] * m[6] + m[9],
                    v[0] * m[1] + v[1] * m[4] + v[2] * m[7] + m[10],
                    v[0] * m[2] + v[1] * m[5] + v[2] * m[8] + m[11],
                ]);
            }
            for t in &obj.triangles {
                // A mirroring transform reverses the winding; restore outward normals.
                let t = if det < 0.0 { [t[0], t[2], t[1]] } else { *t };
                indices.push([v_base + t[0], v_base + t[1], v_base + t[2]]);
                tri_regions.push(region_id);
            }
        }

        Self::from_indexed(&vertices, &indices, Some(&tri_regions), regions)
    }

    pub fn from_3mf_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = read_capped(path.as_ref())?;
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
                for (idx, tri) in self.tris.iter().enumerate().take(end).skip(start) {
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

    /// Distance from `origin` along the unit vector `dir` to the first triangle that the ray
    /// leaves the solid through, ignoring triangle `skip`.
    fn exit_distance(&self, origin: [f64; 3], dir: [f64; 3], skip: usize) -> Option<f64> {
        let mut best = f64::INFINITY;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !ray_hits_box(origin, dir, &node.bounds, best) {
                continue;
            }
            if node.count == 0 {
                stack[sp] = node.first;
                stack[sp + 1] = node.first + 1;
                sp += 2;
                continue;
            }
            let start = node.first as usize;
            for (idx, tri) in self
                .tris
                .iter()
                .enumerate()
                .skip(start)
                .take(node.count as usize)
            {
                if idx != skip
                    && let Some(t) = ray_exit_through(origin, dir, tri)
                    && t < best
                {
                    best = t;
                }
            }
        }
        best.is_finite().then_some(best)
    }

    /// Equal-area samples over one region's triangles, each measured straight through the solid.
    fn region_section(&self, region_id: u16, tri_ids: &[usize], samples: usize) -> RegionSection {
        let tri_area = |i: usize| {
            let t = &self.tris[i];
            0.5 * len3(cross3(sub3(t.b, t.a), sub3(t.c, t.a))) as f64
        };
        let area: f64 = tri_ids.iter().map(|&i| tri_area(i)).sum();
        let step = area / samples as f64;
        let mut depths = Vec::with_capacity(samples);
        let (mut k, mut reached) = (0usize, 0.0f64);
        for &i in tri_ids {
            reached += tri_area(i);
            while k < samples && (k as f64 + 0.5) * step <= reached {
                // Low-discrepancy point in the triangle (R2 sequence folded onto it).
                let (mut u, mut v) = (
                    (0.5 + k as f64 * 0.754_877_666_246_692_7).fract(),
                    (0.5 + k as f64 * 0.569_840_290_998_053_2).fract(),
                );
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                k += 1;
                let t = &self.tris[i];
                let at = |c: usize| {
                    t.a[c] as f64
                        + u * (t.b[c] as f64 - t.a[c] as f64)
                        + v * (t.c[c] as f64 - t.a[c] as f64)
                };
                let inward = [
                    -(t.normal[0] as f64),
                    -(t.normal[1] as f64),
                    -(t.normal[2] as f64),
                ];
                depths.extend(self.exit_distance([at(0), at(1), at(2)], inward, i));
            }
        }
        depths.sort_by(f64::total_cmp);
        RegionSection {
            region_id,
            area_m2: area,
            // An untagged surface is the whole part, where a thin rib is a small share of the area.
            thickness_m: depths
                .get(depths.len() / if region_id == 0 { 20 } else { 10 })
                .copied()
                .unwrap_or(f64::INFINITY),
        }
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
            let sign = if self.winding_number(p) > 0.5 {
                -1.0
            } else {
                1.0
            };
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
                let s = if inside {
                    -1.0 / diff_len
                } else {
                    1.0 / diff_len
                };
                out_normals[i] = [diff[0] * s, diff[1] * s, diff[2] * s];
            } else {
                out_normals[i] = self.tris[tri_idx].normal;
            }
        }
    }

    fn ingestion_flags(&self) -> Vec<PhysicsFlag> {
        self.flags.clone()
    }

    fn section_survey(&self) -> Option<SectionSurvey> {
        let mut by_region: std::collections::BTreeMap<u16, Vec<usize>> = Default::default();
        let (mut volume_m3, mut area_m2) = (0.0f64, 0.0f64);
        let o = self.bounds.center();
        for (i, t) in self.tris.iter().enumerate() {
            by_region.entry(t.region_id).or_default().push(i);
            let n = cross3(sub3(t.b, t.a), sub3(t.c, t.a));
            volume_m3 += dot3(sub3(t.a, o), n) as f64 / 6.0;
            area_m2 += 0.5 * len3(n) as f64;
        }
        let samples = (SURVEY_SAMPLES / by_region.len()).clamp(20, 200);
        let mut regions: Vec<RegionSection> = by_region
            .par_iter()
            .map(|(&id, tris)| self.region_section(id, tris, samples))
            .filter(|r| r.thickness_m.is_finite())
            .collect();
        regions.sort_by(|a, b| a.thickness_m.total_cmp(&b.thickness_m));
        Some(SectionSurvey {
            volume_m3,
            area_m2,
            regions,
        })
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
        debug_assert_eq!(points.len(), out_tags.len());
        let tol = SELECTOR_TOLERANCE_VOXELS * voxel_size;
        for (i, &p) in points.iter().enumerate() {
            let (_, _, tri_idx) = self.closest_triangle(p);
            out_tags[i] = self.tris[tri_idx].region_id;
            let Some(base) = self.bbox_selector_base else {
                continue;
            };
            // Same rule as a Fidget feature SDF: the voxel is within 0.75 h of the selector's
            // plane and the surface there faces that way (outward normal within about 45 degrees of
            // the face direction), so the strips of the neighbouring faces along the edges are
            // not swept into the selector.
            let tri_normal = self.tris[tri_idx].normal;
            let mut best: Option<(f32, u16)> = None;
            for face in 0..6u16 {
                let axis = (face / 2) as usize;
                let (plane, outward) = if face % 2 == 0 {
                    (self.bounds.min[axis], -1.0)
                } else {
                    (self.bounds.max[axis], 1.0)
                };
                let d = (p[axis] - plane).abs();
                if d < tol
                    && tri_normal[axis] * outward >= SELECTOR_MIN_ALIGNMENT
                    && best.is_none_or(|b| d < b.0)
                {
                    best = Some((d, base + face));
                }
            }
            if let Some((_, id)) = best {
                out_tags[i] = id;
            }
        }
    }
}

/// Rays cast by [`GeometrySource::section_survey`], shared between the regions.
const SURVEY_SAMPLES: usize = 20_000;

fn ray_hits_box(o: [f64; 3], d: [f64; 3], b: &Aabb, t_max: f64) -> bool {
    let (mut lo, mut hi) = (0.0f64, t_max);
    for k in 0..3 {
        let (min, max) = (b.min[k] as f64, b.max[k] as f64);
        if d[k].abs() < 1e-12 {
            if o[k] < min || o[k] > max {
                return false;
            }
            continue;
        }
        let (a, c) = ((min - o[k]) / d[k], (max - o[k]) / d[k]);
        lo = lo.max(a.min(c));
        hi = hi.min(a.max(c));
    }
    // Slack for flat boxes, whose two slab distances differ by round-off.
    lo <= hi + 1e-9
}

/// Distance along the ray to `tri` when the ray leaves the solid there (Moeller-Trumbore).
fn ray_exit_through(o: [f64; 3], d: [f64; 3], tri: &Tri) -> Option<f64> {
    let f = |v: [f32; 3]| [v[0] as f64, v[1] as f64, v[2] as f64];
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    // A surface the ray only grazes, or enters through, does not end the section.
    if dot(f(tri.normal), d) <= 1e-3 {
        return None;
    }
    let a = f(tri.a);
    let (e1, e2) = (sub(f(tri.b), a), sub(f(tri.c), a));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det == 0.0 {
        return None;
    }
    let s = sub(o, a);
    let u = dot(s, p) / det;
    let q = cross(s, e1);
    let v = dot(d, q) / det;
    const EDGE: f64 = 1e-9;
    if u < -EDGE || v < -EDGE || u + v > 1.0 + EDGE {
        return None;
    }
    let t = dot(e2, q) / det;
    (t > 0.0).then_some(t)
}

/// Read a mesh file after checking its size against [`MAX_MESH_FILE_BYTES`].
fn read_capped(path: &Path) -> Result<Vec<u8>> {
    let len = std::fs::metadata(path)?.len();
    if len > MAX_MESH_FILE_BYTES as u64 {
        return Err(BlocksError::InvalidMesh(format!(
            "mesh file '{}' is {len} bytes; the limit is {MAX_MESH_FILE_BYTES} bytes",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_MESH_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_MESH_FILE_BYTES {
        return Err(BlocksError::InvalidMesh(format!(
            "mesh file '{}' grew past the {MAX_MESH_FILE_BYTES} byte limit while being read",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Number of triangle edges without an oppositely wound partner, after welding vertices that
/// coincide to within one millionth of the bounding-box diagonal. Zero for a closed,
/// consistently oriented manifold.
fn count_unmatched_edges(vertices: &[[f32; 3]], indices: &[[u32; 3]], bounds: Aabb) -> usize {
    let size = bounds.size();
    let diag = ((size[0] as f64).powi(2) + (size[1] as f64).powi(2) + (size[2] as f64).powi(2))
        .sqrt()
        .max(f64::MIN_POSITIVE);
    let inv_cell = 1.0e6 / diag;
    let mut weld: HashMap<[i64; 3], u32> = HashMap::new();
    let mut welded = vec![u32::MAX; vertices.len()];
    let mut id_of = |vi: u32| -> u32 {
        let slot = welded[vi as usize];
        if slot != u32::MAX {
            return slot;
        }
        let v = vertices[vi as usize];
        let key = [
            ((v[0] - bounds.min[0]) as f64 * inv_cell).round() as i64,
            ((v[1] - bounds.min[1]) as f64 * inv_cell).round() as i64,
            ((v[2] - bounds.min[2]) as f64 * inv_cell).round() as i64,
        ];
        let next = weld.len() as u32;
        let id = *weld.entry(key).or_insert(next);
        welded[vi as usize] = id;
        id
    };
    // Net count per undirected edge: +1 for each use low->high, -1 for high->low.
    let mut balance: HashMap<(u32, u32), i32> = HashMap::new();
    for tri in indices {
        if tri.iter().any(|&i| i as usize >= vertices.len()) {
            continue;
        }
        let w = [id_of(tri[0]), id_of(tri[1]), id_of(tri[2])];
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            if a == b {
                continue;
            }
            if a < b {
                *balance.entry((a, b)).or_insert(0) += 1;
            } else {
                *balance.entry((b, a)).or_insert(0) -= 1;
            }
        }
    }
    balance.values().map(|v| v.unsigned_abs() as usize).sum()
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

/// Value of attribute `name` in an XML start tag. The name must be a whole attribute name
/// (preceded by whitespace), so `x` never matches inside `max`.
fn extract_attr(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    let mut from = 0;
    while let Some(rel) = tag[from..].find(&needle) {
        let at = from + rel;
        let whole = at > 0 && tag.as_bytes()[at - 1].is_ascii_whitespace();
        let start = at + needle.len();
        if whole {
            let end = tag[start..].find('"')?;
            return Some(tag[start..start + end].to_string());
        }
        from = start;
    }
    None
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

    /// The 12 triangles of an outward-wound box as `[a, b, c]` vertex triples.
    fn box_triangles(min: [f32; 3], max: [f32; 3]) -> Vec<[[f32; 3]; 3]> {
        MeshSource::unit_box_tagged(min, max)
            .tris
            .iter()
            .map(|t| [t.a, t.b, t.c])
            .collect()
    }

    fn binary_stl(tris: &[[[f32; 3]; 3]]) -> Vec<u8> {
        let mut bin = vec![0u8; 80];
        bin.extend_from_slice(&(tris.len() as u32).to_le_bytes());
        for t in tris {
            bin.extend_from_slice(&[0u8; 12]);
            for v in t {
                for c in v {
                    bin.extend_from_slice(&c.to_le_bytes());
                }
            }
            bin.extend_from_slice(&0u16.to_le_bytes());
        }
        bin
    }

    fn mesh_err(r: Result<MeshSource>) -> BlocksError {
        match r {
            Ok(_) => panic!("expected an error"),
            Err(e) => e,
        }
    }

    #[test]
    fn inward_wound_and_open_sheet_meshes_are_rejected_with_a_clear_error() {
        let good = box_triangles([0.0, 0.0, 0.0], [0.02, 0.01, 0.01]);
        let ok = MeshSource::from_stl_bytes(&binary_stl(&good), 1.0).unwrap();
        assert!(
            ok.ingestion_flags().is_empty(),
            "{:?}",
            ok.ingestion_flags()
        );

        let flipped: Vec<_> = good.iter().map(|t| [t[0], t[2], t[1]]).collect();
        let e = mesh_err(MeshSource::from_stl_bytes(&binary_stl(&flipped), 1.0));
        assert_eq!(e.code(), "invalid_mesh");
        assert!(e.to_string().contains("wound inward"), "{e}");

        // A single flat face encloses nothing.
        let e = mesh_err(MeshSource::from_stl_bytes(&binary_stl(&good[..2]), 1.0));
        assert!(e.to_string().contains("encloses no volume"), "{e}");
    }

    #[test]
    fn a_mesh_with_a_hole_or_a_flipped_triangle_is_flagged_not_watertight() {
        let good = box_triangles([0.0, 0.0, 0.0], [0.02, 0.01, 0.01]);
        let holed = MeshSource::from_stl_bytes(&binary_stl(&good[..11]), 1.0).unwrap();
        let flags = holed.ingestion_flags();
        assert_eq!(flags.len(), 1, "{flags:?}");
        assert_eq!(flags[0].code, FLAG_MESH_NOT_WATERTIGHT);
        assert_eq!(flags[0].severity, blocks_core::FlagSeverity::Warning);
        assert!(
            flags[0].message.contains("3 triangle edges"),
            "{}",
            flags[0].message
        );

        let mut one_flipped = good.clone();
        one_flipped[0] = [good[0][0], good[0][2], good[0][1]];
        let m = MeshSource::from_stl_bytes(&binary_stl(&one_flipped), 1.0).unwrap();
        assert!(
            m.ingestion_flags()
                .iter()
                .any(|f| f.code == FLAG_MESH_NOT_WATERTIGHT)
        );
    }

    #[test]
    fn non_finite_vertices_caps_and_truncated_files_are_errors() {
        let mut bad = box_triangles([0.0, 0.0, 0.0], [0.02, 0.01, 0.01]);
        bad[3][1][2] = f32::NAN;
        let e = mesh_err(MeshSource::from_stl_bytes(&binary_stl(&bad), 1.0));
        assert!(e.to_string().contains("not finite"), "{e}");
        let e = mesh_err(MeshSource::from_indexed(
            &[[0.0, 0.0, 0.0], [1.0, f32::INFINITY, 0.0], [0.0, 1.0, 0.0]],
            &[[0, 1, 2]],
            None,
            Vec::new(),
        ));
        assert!(e.to_string().contains("not finite"), "{e}");

        // A binary header that promises more triangles than the cap is refused before any
        // allocation; its length does not match so it is not even taken as binary.
        let mut huge = vec![0u8; 84];
        huge[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(MeshSource::from_stl_bytes(&huge, 1.0).is_err());
        let too_many = vec![[0u32, 1, 2]; MAX_MESH_TRIANGLES + 1];
        let e = mesh_err(MeshSource::from_indexed(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &too_many,
            None,
            Vec::new(),
        ));
        assert!(e.to_string().contains("limit"), "{e}");

        for scale in [0.0f32, -1.0, f32::NAN] {
            let good = box_triangles([0.0, 0.0, 0.0], [0.02, 0.01, 0.01]);
            assert!(MeshSource::from_stl_bytes(&binary_stl(&good), scale).is_err());
        }

        // ASCII: an unparsable coordinate, a short vertex and a truncated facet are errors,
        // never skipped (skipping shifts every later triangle).
        let facet = |v: &str| {
            format!(
                "solid s\nfacet normal 0 0 1\n outer loop\n  vertex 0 0 0\n  vertex 1 0 0\n  {v}\n endloop\nendfacet\nendsolid s\n"
            )
        };
        for bad_vertex in [
            "vertex 0 1 abc",
            "vertex 0 1",
            "vertex 0 1 2 3",
            "vertex 0 nan 0",
        ] {
            let e = mesh_err(MeshSource::from_stl_bytes(
                facet(bad_vertex).as_bytes(),
                1.0,
            ));
            assert_eq!(e.code(), "invalid_mesh", "{bad_vertex}: {e}");
            assert!(e.to_string().contains("line 6"), "{bad_vertex}: {e}");
        }
        let truncated =
            "solid s\nfacet normal 0 0 1\n outer loop\n  vertex 0 0 0\n  vertex 1 0 0\n";
        let e = mesh_err(MeshSource::from_stl_bytes(truncated.as_bytes(), 1.0));
        assert!(e.to_string().contains("ends inside a facet"), "{e}");
    }

    #[test]
    fn implausible_part_size_is_flagged_as_a_likely_unit_mistake() {
        // A 20 mm part read with unit_scale 1.0 from a millimetre file is 20 m: plausible.
        // Read as metres from a micron-scale number it is flagged, and so is a 200 m part.
        let tiny = box_triangles([0.0, 0.0, 0.0], [5e-5, 2e-5, 2e-5]);
        let m = MeshSource::from_stl_bytes(&binary_stl(&tiny), 1.0).unwrap();
        assert!(
            m.ingestion_flags()
                .iter()
                .any(|f| f.code == FLAG_GEOMETRY_SCALE_IMPLAUSIBLE)
        );
        let huge = box_triangles([0.0, 0.0, 0.0], [200.0, 10.0, 10.0]);
        let m = MeshSource::from_stl_bytes(&binary_stl(&huge), 1.0).unwrap();
        let f = m.ingestion_flags();
        assert!(f.iter().any(|f| f.code == FLAG_GEOMETRY_SCALE_IMPLAUSIBLE));
        assert!(f[0].message.contains("unit"), "{}", f[0].message);
        // The same file with the right scale is fine.
        let m = MeshSource::from_stl_bytes(&binary_stl(&huge), 1e-3).unwrap();
        assert!(m.ingestion_flags().is_empty());
    }

    #[test]
    fn bbox_face_selectors_tag_a_plain_stl_like_named_faces() {
        let (min, max) = ([0.0f32, 0.0, 0.0], [0.04f32, 0.02, 0.01]);
        let plain = MeshSource::from_stl_bytes(&binary_stl(&box_triangles(min, max)), 1.0).unwrap();
        assert!(plain.feature_regions().is_empty());
        let plain_hash = plain.content_hash();
        let m = plain.with_bbox_face_selectors().unwrap();
        assert_ne!(m.content_hash(), plain_hash);
        let names: Vec<&str> = m
            .feature_regions()
            .iter()
            .map(|r| r.name.as_str())
            .collect();
        assert_eq!(names, DOMAIN_FACE_NAMES);
        let id = |name: &str| {
            m.feature_regions()
                .iter()
                .find(|r| r.name == name)
                .unwrap()
                .id
        };

        let h = 0.002f32;
        let pts = [
            [0.0005, 0.010, 0.005],  // just inside x_min
            [0.0395, 0.010, 0.005],  // just inside x_max
            [0.020, 0.0005, 0.005],  // y_min
            [0.020, 0.0195, 0.005],  // y_max
            [0.020, 0.010, 0.0005],  // z_min
            [0.020, 0.010, 0.0095],  // z_max
            [0.020, 0.010, 0.005],   // mid-body: farther than 0.75 h from every face
            [0.0012, 0.0002, 0.005], // edge voxel: the nearest surface is the y_min face
        ];
        let mut tags = [0u16; 8];
        m.tag_boundary_voxels(&pts, &[[0.0, 0.0, 1.0]; 8], h, &mut tags);
        assert_eq!(
            tags,
            [
                id("x_min"),
                id("x_max"),
                id("y_min"),
                id("y_max"),
                id("z_min"),
                id("z_max"),
                0,
                id("y_min")
            ]
        );
        // The tolerance is 0.75 voxel, measured from the true bounding box.
        let mut t = [0u16; 2];
        m.tag_boundary_voxels(
            &[[0.74 * h, 0.010, 0.005], [0.76 * h, 0.010, 0.005]],
            &[[1.0, 0.0, 0.0]; 2],
            h,
            &mut t,
        );
        assert_eq!(t, [id("x_min"), 0]);

        // A mesh that already names a face `x_min` is not given a second one.
        let named = MeshSource::unit_box_tagged(min, max);
        assert!(named.with_bbox_face_selectors().is_err());
    }

    fn threemf(model_xml: &str) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            let opts = zip::write::SimpleFileOptions::default();
            z.start_file("3D/3dmodel.model", opts).unwrap();
            z.write_all(model_xml.as_bytes()).unwrap();
            z.finish().unwrap();
        }
        buf.into_inner()
    }

    const BOX_MESH_XML: &str = r#"<mesh><vertices>
          <vertex x="0" y="0" z="0"/><vertex x="20" y="0" z="0"/>
          <vertex x="20" y="10" z="0"/><vertex x="0" y="10" z="0"/>
          <vertex x="0" y="0" z="10"/><vertex x="20" y="0" z="10"/>
          <vertex x="20" y="10" z="10"/><vertex x="0" y="10" z="10"/>
        </vertices><triangles>
          <triangle v1="0" v2="3" v3="2"/><triangle v1="0" v2="2" v3="1"/>
          <triangle v1="4" v2="5" v3="6"/><triangle v1="4" v2="6" v3="7"/>
          <triangle v1="0" v2="1" v3="5"/><triangle v1="0" v2="5" v3="4"/>
          <triangle v1="3" v2="7" v3="6"/><triangle v1="3" v2="6" v3="2"/>
          <triangle v1="0" v2="4" v3="7"/><triangle v1="0" v2="7" v3="3"/>
          <triangle v1="1" v2="2" v3="6"/><triangle v1="1" v2="6" v3="5"/>
        </triangles></mesh>"#;

    #[test]
    fn threemf_build_transforms_are_applied_and_bad_content_is_refused() {
        // Rotation by 90 degrees about Z (x -> y, y -> -x) plus a 100 mm shift along X.
        let xml = format!(
            r#"<model unit="millimeter"><resources><object id="1" name="part" type="model">{BOX_MESH_XML}</object></resources>
            <build><item objectid="1" transform="0 1 0 -1 0 0 0 0 1 100 0 0"/></build></model>"#
        );
        let m = MeshSource::from_3mf_bytes(&threemf(&xml)).unwrap();
        let b = m.bounds();
        assert!(
            (b.min[0] - 0.090).abs() < 1e-6 && (b.max[0] - 0.100).abs() < 1e-6,
            "{b:?}"
        );
        assert!(
            (b.min[1] - 0.0).abs() < 1e-6 && (b.max[1] - 0.020).abs() < 1e-6,
            "{b:?}"
        );
        assert!(m.ingestion_flags().is_empty());
        let mut phi = [0.0f32; 1];
        m.eval_sdf_batch(&[[0.095, 0.010, 0.005]], &mut phi);
        assert!(phi[0] < 0.0);

        // A mirroring transform keeps the body solid (winding is restored).
        let mirrored = format!(
            r#"<model unit="millimeter"><resources><object id="1" type="model">{BOX_MESH_XML}</object></resources>
            <build><item objectid="1" transform="-1 0 0 0 1 0 0 0 1 0 0 0"/></build></model>"#
        );
        let m = MeshSource::from_3mf_bytes(&threemf(&mirrored)).unwrap();
        assert!((m.bounds().min[0] + 0.020).abs() < 1e-6);
        assert_eq!(m.feature_regions()[0].name, "object_1");

        let refuse = |xml: String, needle: &str| {
            let e = mesh_err(MeshSource::from_3mf_bytes(&threemf(&xml)));
            assert_eq!(e.code(), "invalid_mesh", "{e}");
            assert!(e.to_string().contains(needle), "wanted '{needle}' in: {e}");
        };
        refuse(
            format!(
                r#"<model unit="millimeter"><resources><object id="1" type="model">{BOX_MESH_XML}</object>
                <object id="2" type="model"><components><component objectid="1"/></components></object></resources></model>"#
            ),
            "components",
        );
        refuse(
            format!(
                r#"<model unit="furlong"><resources><object id="1" type="model">{BOX_MESH_XML}</object></resources></model>"#
            ),
            "unknown unit",
        );
        refuse(
            format!(
                r#"<model unit="millimeter"><resources><object id="1" type="model">{}</object></resources></model>"#,
                BOX_MESH_XML.replace(
                    r#"<vertex x="20" y="0" z="0"/>"#,
                    r#"<vertex x="twenty" y="0" z="0"/>"#
                )
            ),
            "attribute 'x'",
        );
        refuse(
            format!(
                r#"<model unit="millimeter"><resources><object id="1" type="model">{}</object></resources></model>"#,
                BOX_MESH_XML.replace(
                    r#"<triangle v1="1" v2="6" v3="5"/>"#,
                    r#"<triangle v1="1" v2="6" v3="99"/>"#
                )
            ),
            "out of range",
        );
        refuse(
            format!(
                r#"<model unit="millimeter"><resources><object id="1" type="model">{BOX_MESH_XML}</object></resources>
                <build><item objectid="1" transform="1 0 0 0 1 0"/></build></model>"#
            ),
            "12 finite numbers",
        );
        // Attribute names are matched whole: `max="..."` is not `x="..."`.
        assert_eq!(
            extract_attr(r#"<vertex max="9" x="1""#, "x").as_deref(),
            Some("1")
        );
        assert_eq!(extract_attr(r#"<vertex max="9""#, "x"), None);
    }
}
