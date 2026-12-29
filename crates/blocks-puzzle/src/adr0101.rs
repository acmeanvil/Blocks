//! Puzzle ADR 0101 Design Package manifest (`design.json`) and geometric face-signature
//! manifest (`names.json`) reader, writer, validator, and `BrickGrid` signature extractor.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use blocks_core::{BlocksError, FeatureRegion, Result, unpack_oct_normal};
use blocks_geometry::MeshSource;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, CELL_CUT_BOUNDARY, unpack_cell_class, unpack_region_id};
use serde::{Deserialize, Serialize};

pub const ADR0101_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub program: String,
    pub version: String,
    pub design_hash: String,
    pub timestamp_unix_s: u64,
}

impl Provenance {
    pub fn from_blocks(design_hash: u64) -> Self {
        let timestamp_unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            program: "blocks".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            design_hash: format!("{design_hash:016x}"),
            timestamp_unix_s,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignParameter {
    pub name: String,
    pub value: f64,
    pub unit: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartKind {
    Explicit,
    Implicit,
    Combined,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignPart {
    pub name: String,
    pub kind: PartKind,
    /// Path relative to the design package root (e.g. `part.step`, `part.3mf`, `part.stl`).
    pub geometry_file: String,
    /// Relative path to `names.json` for explicit / tagged parts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub names_file: Option<String>,
    /// Optional relative path to a voxel grid / field file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_file: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignInterface {
    pub explicit_part: String,
    pub explicit_face: String,
    pub implicit_part: String,
    #[serde(default = "default_bonded")]
    pub tie_mode: String,
}

fn default_bonded() -> String {
    "bonded".into()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignFieldRef {
    pub name: String,
    pub file: String,
    pub part: String,
    pub role: String,
    pub unit: String,
}

/// Top-level `design.json` manifest following Puzzle ADR 0101 (`format: 1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignManifest {
    pub format: u32,
    pub name: String,
    /// Length unit of every geometry & signature file in the package (`"m"` or `"mm"`).
    pub units: String,
    pub provenance: Provenance,
    #[serde(default)]
    pub parameters: Vec<DesignParameter>,
    pub parts: Vec<DesignPart>,
    #[serde(default)]
    pub interfaces: Vec<DesignInterface>,
    #[serde(default)]
    pub fields: Vec<DesignFieldRef>,
    /// Optional link to `blocks_estimate.json` inside the package.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocks_estimate: Option<String>,
}

/// Geometric face signature matching Puzzle ADR 0004 / ADR 0101 (`names.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceSignature {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_ref: Option<String>,
    /// `"planar"`, `"curved"`, or `"region"`.
    pub kind: String,
    pub area: f64,
    pub centre: [f64; 3],
    pub normal: [f64; 3],
    /// `[min, max]` axis-aligned bounding box in the manifest's `units`.
    pub bbox: [[f64; 3]; 2],
}

/// Sidecar `names.json` carrying named face selections + geometric signatures.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NamesManifest {
    pub format: u32,
    pub units: String,
    pub faces: Vec<FaceSignature>,
}

/// Extract exact geometric face signatures (`area`, `centre`, `normal`, `bbox`, `kind`)
/// for every named `FeatureRegion` directly from `BrickGrid`'s cut-cell voxels.
pub fn extract_face_signatures(grid: &BrickGrid, regions: &[FeatureRegion]) -> NamesManifest {
    #[derive(Default)]
    struct Accum {
        area: f64,
        c_sum: [f64; 3],
        n_sum: [f64; 3],
        bmin: [f64; 3],
        bmax: [f64; 3],
        count: usize,
    }

    let mut acc: HashMap<u16, Accum> = HashMap::new();
    let h = grid.voxel_size as f64;

    for (b_id, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
        let base = b_id * BRICK_VOL;
        let ox = grid.origin[0] as f64 + (bx as usize * BRICK_DIM) as f64 * h;
        let oy = grid.origin[1] as f64 + (by as usize * BRICK_DIM) as f64 * h;
        let oz = grid.origin[2] as f64 + (bz as usize * BRICK_DIM) as f64 * h;
        for lz in 0..BRICK_DIM {
            let z = oz + (lz as f64 + 0.5) * h;
            for ly in 0..BRICK_DIM {
                let y = oy + (ly as f64 + 0.5) * h;
                for lx in 0..BRICK_DIM {
                    let idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    let fr = grid.flags_region[idx];
                    if unpack_cell_class(fr) != CELL_CUT_BOUNDARY {
                        continue;
                    }
                    let rid = unpack_region_id(fr);
                    if rid == 0 {
                        continue;
                    }
                    let area = grid.surf_area[idx] as f64;
                    if area <= 0.0 {
                        continue;
                    }
                    let x = ox + (lx as f64 + 0.5) * h;
                    let n = unpack_oct_normal(grid.surf_normal_oct[idx]);
                    // Project voxel centre onto the local cut plane phi = 0 for tighter centre/bbox.
                    let phi = grid.phi[idx] as f64;
                    let px = x - phi * n[0] as f64;
                    let py = y - phi * n[1] as f64;
                    let pz = z - phi * n[2] as f64;

                    let e = acc.entry(rid).or_insert_with(|| Accum {
                        area: 0.0,
                        c_sum: [0.0; 3],
                        n_sum: [0.0; 3],
                        bmin: [f64::INFINITY; 3],
                        bmax: [f64::NEG_INFINITY; 3],
                        count: 0,
                    });
                    e.area += area;
                    e.c_sum[0] += area * px;
                    e.c_sum[1] += area * py;
                    e.c_sum[2] += area * pz;
                    e.n_sum[0] += area * n[0] as f64;
                    e.n_sum[1] += area * n[1] as f64;
                    e.n_sum[2] += area * n[2] as f64;
                    e.bmin[0] = e.bmin[0].min(px - 0.5 * h);
                    e.bmin[1] = e.bmin[1].min(py - 0.5 * h);
                    e.bmin[2] = e.bmin[2].min(pz - 0.5 * h);
                    e.bmax[0] = e.bmax[0].max(px + 0.5 * h);
                    e.bmax[1] = e.bmax[1].max(py + 0.5 * h);
                    e.bmax[2] = e.bmax[2].max(pz + 0.5 * h);
                    e.count += 1;
                }
            }
        }
    }

    let mut faces = Vec::with_capacity(regions.len());
    for reg in regions {
        if let Some(a) = acc.get(&reg.id)
            && a.area > 0.0
        {
            let centre = [
                a.c_sum[0] / a.area,
                a.c_sum[1] / a.area,
                a.c_sum[2] / a.area,
            ];
            let n_mean = [
                a.n_sum[0] / a.area,
                a.n_sum[1] / a.area,
                a.n_sum[2] / a.area,
            ];
            let n_len =
                (n_mean[0] * n_mean[0] + n_mean[1] * n_mean[1] + n_mean[2] * n_mean[2]).sqrt();
            // A planar face has |mean unit normal| ~= 1.0; a cylindrical/curved face has < 0.98.
            let kind = if n_len > 0.98 { "planar" } else { "curved" }.to_string();
            let normal = if n_len > 1e-9 {
                [n_mean[0] / n_len, n_mean[1] / n_len, n_mean[2] / n_len]
            } else {
                [0.0, 0.0, 1.0]
            };
            faces.push(FaceSignature {
                name: reg.name.clone(),
                entity_ref: reg.entity_ref.clone(),
                kind,
                area: a.area,
                centre,
                normal,
                bbox: [a.bmin, a.bmax],
            });
        } else {
            faces.push(FaceSignature {
                name: reg.name.clone(),
                entity_ref: reg.entity_ref.clone(),
                kind: "region".into(),
                area: 0.0,
                centre: [0.0; 3],
                normal: [0.0, 0.0, 1.0],
                bbox: [[0.0; 3], [0.0; 3]],
            });
        }
    }

    NamesManifest {
        format: ADR0101_FORMAT_VERSION,
        units: "m".into(),
        faces,
    }
}

/// Validate a Puzzle ADR 0101 Design Package folder on disk.
/// Refuses unknown newer format versions by name, verifies referenced files exist,
/// and validates `names.json` when referenced.
pub fn validate_package(dir: &Path) -> Result<DesignManifest> {
    let manifest_path = dir.join("design.json");
    let raw = fs::read_to_string(&manifest_path)?;
    let manifest: DesignManifest = serde_json::from_str(&raw).map_err(|e| {
        BlocksError::InvalidParameter(format!("invalid design.json JSON: {e}"))
    })?;

    if manifest.format != ADR0101_FORMAT_VERSION {
        return Err(BlocksError::InvalidParameter(format!(
            "unsupported design package format version {} (this build supports format {})",
            manifest.format, ADR0101_FORMAT_VERSION
        )));
    }
    if manifest.parts.is_empty() {
        return Err(BlocksError::InvalidParameter(
            "design.json must declare at least one part".into(),
        ));
    }

    for part in &manifest.parts {
        let gp = dir.join(&part.geometry_file);
        if !gp.exists() {
            return Err(BlocksError::InvalidParameter(format!(
                "design package part '{}' references missing geometry file '{}'",
                part.name, part.geometry_file
            )));
        }
        if let Some(nf) = &part.names_file {
            let np = dir.join(nf);
            let nraw = fs::read_to_string(&np)?;
            let names: NamesManifest = serde_json::from_str(&nraw).map_err(|e| {
                BlocksError::InvalidParameter(format!("invalid names.json: {e}"))
            })?;
            if names.format != ADR0101_FORMAT_VERSION {
                return Err(BlocksError::InvalidParameter(format!(
                    "unsupported names.json format {}",
                    names.format
                )));
            }
        }
    }

    for field in &manifest.fields {
        let fp = dir.join(&field.file);
        if !fp.exists() {
            return Err(BlocksError::InvalidParameter(format!(
                "design package field '{}' references missing file '{}'",
                field.name, field.file
            )));
        }
    }

    if let Some(est) = &manifest.blocks_estimate {
        let ep = dir.join(est);
        if !ep.exists() {
            return Err(BlocksError::InvalidParameter(format!(
                "design package references missing blocks_estimate '{}'",
                est
            )));
        }
    }

    Ok(manifest)
}

/// Load a closed triangle mesh part (`.3mf` or `.stl`) from an ADR 0101 Design Package folder.
pub fn load_design_package_mesh(
    dir: &Path,
) -> Result<(DesignManifest, Option<NamesManifest>, MeshSource)> {
    let manifest = validate_package(dir)?;
    let unit_scale = match manifest.units.as_str() {
        "m" | "meter" | "metre" => 1.0f32,
        "mm" | "millimeter" | "millimetre" => 1e-3f32,
        "cm" => 1e-2f32,
        "in" | "inch" => 0.0254f32,
        other => {
            return Err(BlocksError::InvalidParameter(format!(
                "unsupported ADR 0101 unit '{other}'"
            )));
        }
    };

    let part = manifest
        .parts
        .iter()
        .find(|p| {
            let lower = p.geometry_file.to_ascii_lowercase();
            lower.ends_with(".3mf") || lower.ends_with(".stl")
        })
        .ok_or_else(|| {
            BlocksError::InvalidGeometry(
                "ADR 0101 package has no .3mf or .stl mesh part directly loadable without a B-Rep tessellator".into(),
            )
        })?;

    let names = if let Some(nf) = &part.names_file {
        let raw = fs::read_to_string(dir.join(nf))?;
        Some(
            serde_json::from_str::<NamesManifest>(&raw)
                .map_err(|e| BlocksError::InvalidParameter(format!("invalid {nf}: {e}")))?,
        )
    } else {
        None
    };

    let geom_path = dir.join(&part.geometry_file);
    let lower = part.geometry_file.to_ascii_lowercase();
    let mesh = if lower.ends_with(".3mf") {
        MeshSource::from_3mf_file(&geom_path)?
    } else {
        MeshSource::from_stl_file(&geom_path, unit_scale)?
    };

    Ok((manifest, names, mesh))
}
