//! `blocks_estimate.json` schema, Puzzle ADR 0019 `MeshRecipe.controls` (`BallControl`/`BoxControl`)
//! hotspot oracle, and end-to-end ADR 0101 escalation package exporter.

use std::fs;
use std::path::{Path, PathBuf};

use blocks_core::{BlocksError, ConfidenceReport, Hotspot, Result, StudySpec};
use blocks_grid::BrickGrid;
use serde::{Deserialize, Serialize};

use crate::adr0101::{
    ADR0101_FORMAT_VERSION, DesignFieldRef, DesignManifest, DesignParameter, DesignPart, PartKind,
    Provenance, extract_face_signatures,
};
use crate::vti::{VtiField, write_vti_from_grid};

/// Exact match to Puzzle's `Quantity` Pydantic schema (`src/puzzle/model/schema.py`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PuzzleQuantity {
    pub value: f64,
    pub unit: String,
}

impl PuzzleQuantity {
    pub fn metres(value: f64) -> Self {
        Self {
            value,
            unit: "m".into(),
        }
    }
}

/// Exact match to Puzzle's `MeshRecipe.controls` discriminated union (`extra = "forbid"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PuzzleMeshControl {
    Ball {
        name: String,
        centre: [f64; 3],
        radius: PuzzleQuantity,
        size: PuzzleQuantity,
    },
    Box {
        name: String,
        low: [f64; 3],
        high: [f64; 3],
        size: PuzzleQuantity,
    },
}

/// Engineering rationale linking a generated `PuzzleMeshControl` back to its Blocks hotspot
/// and persistent `FeatureRegion` / Sprint `EntityRef`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HotspotAnnotation {
    pub control_name: String,
    pub rank: usize,
    pub quantity: String,
    pub value_si: f64,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_ref: Option<String>,
}

/// Ballpark scalar engineering outputs summarized in `blocks_estimate.json`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EstimateScalars {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_displacement_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_von_mises_pa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_safety_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass_kg: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modal_frequencies_hz: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_temperature_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temperature_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_heat_flow_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_drop_pa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drag_force_n: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drag_coefficient: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_velocity_m_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mach: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solve_time_ms: Option<f64>,
}

/// Complete `blocks_estimate.json` handoff payload written inside an ADR 0101 package.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlocksEstimate {
    pub format: u32,
    pub study_spec: StudySpec,
    pub estimates: EstimateScalars,
    pub confidence: ConfidenceReport,
    /// Directly compatible with Puzzle's `MeshRecipe.controls` (`BallControl` / `BoxControl`).
    pub mesh_controls: Vec<PuzzleMeshControl>,
    pub hotspot_annotations: Vec<HotspotAnnotation>,
    pub hotspots: Vec<Hotspot>,
}

/// Convert Blocks Top-K hotspots into Puzzle ADR 0019 `BallControl` mesh-refinement hints.
pub fn mesh_controls_from_hotspots(
    hotspots: &[Hotspot],
    voxel_size_m: f32,
) -> (Vec<PuzzleMeshControl>, Vec<HotspotAnnotation>) {
    let mut controls = Vec::with_capacity(hotspots.len());
    let mut annotations = Vec::with_capacity(hotspots.len());

    for hs in hotspots {
        let radius = (hs.suggested_refine_radius_m as f64).max(2.0 * voxel_size_m as f64);
        let suggested_size = (0.35 * voxel_size_m as f64)
            .max(radius / 6.0)
            .min(0.75 * voxel_size_m as f64);
        let region_label = hs
            .region_name
            .as_deref()
            .or(hs.entity_ref.as_deref())
            .unwrap_or("interior");
        let name = format!("blocks_hotspot_{}_{}", hs.rank, sanitize_name(region_label));

        controls.push(PuzzleMeshControl::Ball {
            name: name.clone(),
            centre: [
                hs.position_m[0] as f64,
                hs.position_m[1] as f64,
                hs.position_m[2] as f64,
            ],
            radius: PuzzleQuantity::metres(radius),
            size: PuzzleQuantity::metres(suggested_size),
        });
        annotations.push(HotspotAnnotation {
            control_name: name,
            rank: hs.rank,
            quantity: hs.quantity.clone(),
            value_si: hs.value_si,
            reason: format!(
                "Blocks rank-{} {} peak ({:.3e} SI) near {}",
                hs.rank, hs.quantity, hs.value_si, region_label
            ),
            region_name: hs.region_name.clone(),
            entity_ref: hs.entity_ref.clone(),
        });
    }

    (controls, annotations)
}

fn sanitize_name(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

pub struct ExportOptions<'a> {
    pub design_name: &'a str,
    pub part_name: &'a str,
    pub part_kind: PartKind,
    /// Optional existing CAD file (`.step`, `.3mf`, `.stl`) to copy into the package.
    pub source_geometry_path: Option<&'a Path>,
    /// Optional design parameters recorded in `design.json`.
    pub parameters: Vec<DesignParameter>,
    /// Write `blocks_fields.vti` alongside the manifest.
    pub write_vti: bool,
    /// Extra solver fields to embed into `blocks_fields.vti` (on dense brick-grid indexing).
    pub extra_vti_fields: Vec<VtiField>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportedPackage {
    pub package_dir: PathBuf,
    pub design_json: PathBuf,
    pub names_json: PathBuf,
    pub blocks_estimate_json: PathBuf,
    pub vti_file: Option<PathBuf>,
    pub geometry_file: PathBuf,
    pub mesh_controls_count: usize,
    pub face_signatures_count: usize,
}

/// Emit a complete Puzzle ADR 0101 Design Package + `blocks_estimate.json` + optional `.vti`.
pub fn export_puzzle_handoff(
    out_dir: &Path,
    grid: &BrickGrid,
    study: &StudySpec,
    estimates: EstimateScalars,
    confidence: ConfidenceReport,
    hotspots: &[Hotspot],
    options: ExportOptions<'_>,
) -> Result<ExportedPackage> {
    fs::create_dir_all(out_dir)?;

    // 1. Copy source CAD geometry (STEP/3MF/STL) or emit an ASCII STL proxy of active surface voxels.
    let geometry_filename = if let Some(src) = options.source_geometry_path {
        let fname = src
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("part.stl")
            .to_string();
        let dst = out_dir.join(&fname);
        fs::copy(src, &dst)?;
        fname
    } else {
        let fname = format!("{}.stl", sanitize_name(options.part_name));
        let dst = out_dir.join(&fname);
        write_voxel_surface_stl(&dst, grid)?;
        fname
    };

    // 2. Write names.json with exact cut-cell geometric signatures.
    let names_manifest = extract_face_signatures(grid, &grid.regions);
    let names_json_path = out_dir.join("names.json");
    let names_str = serde_json::to_string_pretty(&names_manifest)
        .map_err(|e| BlocksError::InvalidParameter(format!("failed serializing names.json: {e}")))?;
    fs::write(&names_json_path, names_str)?;

    // 3. Write optional blocks_fields.vti.
    let mut fields = Vec::new();
    let vti_file = if options.write_vti {
        let vti_path = out_dir.join("blocks_fields.vti");
        write_vti_from_grid(&vti_path, grid, &options.extra_vti_fields)?;
        fields.push(DesignFieldRef {
            name: "blocks_sdf".into(),
            file: "blocks_fields.vti".into(),
            part: options.part_name.into(),
            role: "signed_distance".into(),
            unit: "m".into(),
        });
        for ef in &options.extra_vti_fields {
            fields.push(DesignFieldRef {
                name: ef.name.clone(),
                file: "blocks_fields.vti".into(),
                part: options.part_name.into(),
                role: ef.role.clone(),
                unit: ef.unit.clone(),
            });
        }
        Some(vti_path)
    } else {
        None
    };

    // 4. Write blocks_estimate.json (study spec + estimates + ConfidenceReport + Puzzle MeshControls).
    let (mesh_controls, hotspot_annotations) =
        mesh_controls_from_hotspots(hotspots, grid.voxel_size);
    let mesh_controls_count = mesh_controls.len();
    let estimate_doc = BlocksEstimate {
        format: ADR0101_FORMAT_VERSION,
        study_spec: study.clone(),
        estimates,
        confidence,
        mesh_controls,
        hotspot_annotations,
        hotspots: hotspots.to_vec(),
    };
    let estimate_path = out_dir.join("blocks_estimate.json");
    let est_str = serde_json::to_string_pretty(&estimate_doc).map_err(|e| {
        BlocksError::InvalidParameter(format!("failed serializing blocks_estimate.json: {e}"))
    })?;
    fs::write(&estimate_path, est_str)?;

    // 5. Write ADR 0101 design.json manifest.
    let design_manifest = DesignManifest {
        format: ADR0101_FORMAT_VERSION,
        name: options.design_name.into(),
        units: "m".into(),
        provenance: Provenance::from_blocks(grid.geometry_hash),
        parameters: options.parameters,
        parts: vec![DesignPart {
            name: options.part_name.into(),
            kind: options.part_kind,
            geometry_file: geometry_filename.clone(),
            names_file: Some("names.json".into()),
            field_file: vti_file.as_ref().map(|_| "blocks_fields.vti".into()),
        }],
        interfaces: Vec::new(),
        fields,
        blocks_estimate: Some("blocks_estimate.json".into()),
    };
    let design_json_path = out_dir.join("design.json");
    let design_str = serde_json::to_string_pretty(&design_manifest).map_err(|e| {
        BlocksError::InvalidParameter(format!("failed serializing design.json: {e}"))
    })?;
    fs::write(&design_json_path, design_str)?;

    Ok(ExportedPackage {
        package_dir: out_dir.to_path_buf(),
        design_json: design_json_path,
        names_json: names_json_path,
        blocks_estimate_json: estimate_path,
        vti_file,
        geometry_file: out_dir.join(geometry_filename),
        mesh_controls_count,
        face_signatures_count: names_manifest.faces.len(),
    })
}

/// Emit a watertight closed ASCII STL of all solid voxels (`vol_frac >= 0.5`) when no original
/// B-Rep / 3MF / STL source path was supplied (e.g. direct Fidget SDF export without external mesh).
fn write_voxel_surface_stl(path: &Path, grid: &BrickGrid) -> Result<()> {
    use blocks_grid::{BRICK_DIM, BRICK_VOL, EMPTY_BRICK};
    use std::fmt::Write as _;

    let [nbx, nby, nbz] = [
        grid.brick_dims[0] as usize,
        grid.brick_dims[1] as usize,
        grid.brick_dims[2] as usize,
    ];
    let is_solid = |gx: isize, gy: isize, gz: isize| -> bool {
        if gx < 0 || gy < 0 || gz < 0 {
            return false;
        }
        let (ux, uy, uz) = (gx as usize, gy as usize, gz as usize);
        let (bx, by, bz) = (ux / BRICK_DIM, uy / BRICK_DIM, uz / BRICK_DIM);
        if bx >= nbx || by >= nby || bz >= nbz {
            return false;
        }
        let b_id = grid.coarse_dir[bx + nbx * (by + nby * bz)];
        if b_id == EMPTY_BRICK {
            return false;
        }
        let (lx, ly, lz) = (ux % BRICK_DIM, uy % BRICK_DIM, uz % BRICK_DIM);
        let idx = b_id as usize * BRICK_VOL + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
        grid.vol_frac[idx] >= 0.5
    };

    let h = grid.voxel_size;
    let mut out = String::from("solid blocks_part\n");

    let mut push_quad = |n: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]| {
        let _ = writeln!(
            out,
            "  facet normal {} {} {}\n    outer loop\n      vertex {} {} {}\n      vertex {} {} {}\n      vertex {} {} {}\n    endloop\n  endfacet",
            n[0], n[1], n[2], a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]
        );
        let _ = writeln!(
            out,
            "  facet normal {} {} {}\n    outer loop\n      vertex {} {} {}\n      vertex {} {} {}\n      vertex {} {} {}\n    endloop\n  endfacet",
            n[0], n[1], n[2], a[0], a[1], a[2], c[0], c[1], c[2], d[0], d[1], d[2]
        );
    };

    for (b_id, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
        let base = b_id * BRICK_VOL;
        for lz in 0..BRICK_DIM {
            let gz = (bz as usize * BRICK_DIM + lz) as isize;
            let z0 = grid.origin[2] + gz as f32 * h;
            let z1 = z0 + h;
            for ly in 0..BRICK_DIM {
                let gy = (by as usize * BRICK_DIM + ly) as isize;
                let y0 = grid.origin[1] + gy as f32 * h;
                let y1 = y0 + h;
                for lx in 0..BRICK_DIM {
                    let idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    if grid.vol_frac[idx] < 0.5 {
                        continue;
                    }
                    let gx = (bx as usize * BRICK_DIM + lx) as isize;
                    let x0 = grid.origin[0] + gx as f32 * h;
                    let x1 = x0 + h;
                    if !is_solid(gx - 1, gy, gz) {
                        push_quad([-1.0, 0.0, 0.0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]);
                    }
                    if !is_solid(gx + 1, gy, gz) {
                        push_quad([1.0, 0.0, 0.0], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]);
                    }
                    if !is_solid(gx, gy - 1, gz) {
                        push_quad([0.0, -1.0, 0.0], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]);
                    }
                    if !is_solid(gx, gy + 1, gz) {
                        push_quad([0.0, 1.0, 0.0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]);
                    }
                    if !is_solid(gx, gy, gz - 1) {
                        push_quad([0.0, 0.0, -1.0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]);
                    }
                    if !is_solid(gx, gy, gz + 1) {
                        push_quad([0.0, 0.0, 1.0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]);
                    }
                }
            }
        }
    }
    out.push_str("endsolid blocks_part\n");
    fs::write(path, out)?;
    Ok(())
}
