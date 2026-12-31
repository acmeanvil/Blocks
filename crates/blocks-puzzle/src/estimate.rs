//! Study bundle exporter: an inspection folder for one solved Blocks study.
//!
//! A study bundle is **not** a hand-off format and nothing imports it as a study. It exists so a
//! person (or a script) can look at what Blocks computed:
//!
//! | File | Content |
//! |---|---|
//! | `bundle.json` | bundle manifest: what each file is, units, and how the geometry was produced |
//! | `blocks_estimate.json` | study spec, scalar estimates, confidence report, hotspots, suggested refinement regions |
//! | `blocks_fields.vti` | dense fields on the voxel grid (VTK ImageData, e.g. for ParaView) |
//! | `blocks_fields.csv` | the same fields, one row per non-empty voxel |
//! | geometry file | a copy of the source STL / 3MF, or a voxel-surface STL **proxy** (`kind: "voxel_proxy"`) |
//! | `design.json`, `names.json` | geometry manifest and face signatures, so Blocks can reload the bundle's geometry |
//!
//! The route from a Sprint design to a full-fidelity Puzzle solve is Sprint's native
//! Puzzle-project export, not this folder.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use blocks_core::{BlocksError, ConfidenceReport, Hotspot, Result, StudySpec};
use blocks_grid::BrickGrid;
use serde::{Deserialize, Serialize};

use crate::design_package::{
    ADR0101_FORMAT_VERSION, DesignFieldRef, DesignManifest, DesignParameter, DesignPart, PartKind,
    Provenance, extract_face_signatures,
};
use crate::vti::{VtiField, write_fields_csv, write_vti_from_grid};

/// A value with its unit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quantity {
    pub value: f64,
    pub unit: String,
}

impl Quantity {
    pub fn metres(value: f64) -> Self {
        Self {
            value,
            unit: "m".into(),
        }
    }
}

/// A region where a finer mesh / voxel size is suggested, derived from a hotspot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MeshControl {
    Ball {
        name: String,
        centre: [f64; 3],
        radius: Quantity,
        size: Quantity,
    },
    Box {
        name: String,
        low: [f64; 3],
        high: [f64; 3],
        size: Quantity,
    },
}

/// Engineering rationale linking a suggested `MeshControl` back to its Blocks hotspot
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

/// The `blocks_estimate.json` document of a study bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlocksEstimate {
    pub format: u32,
    pub study_spec: StudySpec,
    pub estimates: EstimateScalars,
    pub confidence: ConfidenceReport,
    /// Suggested refinement regions around the hotspots (ball or box, sizes in metres).
    pub mesh_controls: Vec<MeshControl>,
    pub hotspot_annotations: Vec<HotspotAnnotation>,
    pub hotspots: Vec<Hotspot>,
}

/// Convert Blocks top-K hotspots into suggested ball-shaped refinement regions.
pub fn mesh_controls_from_hotspots(
    hotspots: &[Hotspot],
    voxel_size_m: f32,
) -> (Vec<MeshControl>, Vec<HotspotAnnotation>) {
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

        controls.push(MeshControl::Ball {
            name: name.clone(),
            centre: [
                hs.position_m[0] as f64,
                hs.position_m[1] as f64,
                hs.position_m[2] as f64,
            ],
            radius: Quantity::metres(radius),
            size: Quantity::metres(suggested_size),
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
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub struct ExportOptions<'a> {
    pub design_name: &'a str,
    pub part_name: &'a str,
    pub part_kind: PartKind,
    /// Optional existing geometry file (`.3mf`, `.stl`, ...) to copy into the bundle. Without
    /// it the bundle carries a voxel-surface STL proxy, labelled as such.
    pub source_geometry_path: Option<&'a Path>,
    /// Optional design parameters recorded in `design.json`.
    pub parameters: Vec<DesignParameter>,
    /// Write the field files (`blocks_fields.vti` and `blocks_fields.csv`).
    pub write_vti: bool,
    /// Solver fields to write into the field files (on dense brick-grid indexing).
    pub extra_vti_fields: Vec<VtiField>,
}

/// How the geometry file of a bundle was produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleGeometryKind {
    /// A byte-for-byte copy of the geometry file the model was loaded from.
    SourceCopy,
    /// A stair-stepped surface of the solid voxels. It is a visual proxy at voxel resolution,
    /// not the design geometry, and must not be used as CAD or meshed as if it were.
    VoxelProxy,
}

/// Geometry entry of `bundle.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BundleGeometry {
    pub file: String,
    pub kind: BundleGeometryKind,
    pub units: String,
    pub note: String,
}

/// One field-file entry of `bundle.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BundleFieldFile {
    pub file: String,
    /// `"vti"` (VTK XML ImageData, dense grid) or `"csv"` (one row per non-empty voxel).
    pub format: String,
    /// `name [unit]` of every field in the file.
    pub fields: Vec<String>,
}

/// `bundle.json`: the manifest of a study bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudyBundleManifest {
    pub format: u32,
    /// Always `"blocks_study_bundle"`.
    pub bundle_kind: String,
    /// States what the folder is for, in plain words.
    pub purpose: String,
    pub name: String,
    pub provenance: Provenance,
    pub estimate_file: String,
    pub geometry: BundleGeometry,
    pub field_files: Vec<BundleFieldFile>,
    pub names_file: String,
    pub design_file: String,
}

pub const STUDY_BUNDLE_FORMAT_VERSION: u32 = 1;
pub const STUDY_BUNDLE_KIND: &str = "blocks_study_bundle";
const STUDY_BUNDLE_PURPOSE: &str = "Inspection copy of one Blocks estimate (scalars, confidence report, hotspots, fields, geometry). It is not an import format for any solver; for a full-fidelity solve export the study to Puzzle from Sprint.";

/// What an export wrote. Paths are absolute when the destination was.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StudyBundle {
    pub package_dir: PathBuf,
    pub bundle_json: PathBuf,
    pub design_json: PathBuf,
    pub names_json: PathBuf,
    pub blocks_estimate_json: PathBuf,
    pub vti_file: Option<PathBuf>,
    pub csv_file: Option<PathBuf>,
    pub geometry_file: PathBuf,
    /// `voxel_proxy` when the geometry file is a voxel-surface stand-in, not the design.
    pub geometry_kind: BundleGeometryKind,
    pub mesh_controls_count: usize,
    pub face_signatures_count: usize,
}

/// What `export_study_bundle_with_policy` may do to a destination directory that already
/// holds files. The default refuses, so an export can never clobber unrelated files by accident.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExportPolicy {
    /// Allow exporting into an existing, non-empty directory. Only the bundle's own files
    /// (`bundle.json`, `design.json`, `names.json`, `blocks_estimate.json`, `blocks_fields.vti`,
    /// `blocks_fields.csv`, the geometry file) are replaced; every other file in the directory
    /// is left untouched.
    pub overwrite_existing: bool,
}

/// File names the exporter writes itself; a source geometry file may not use one of them.
const RESERVED_PACKAGE_FILES: &[&str] = &[
    "bundle.json",
    "blocks_fields.csv",
    "design.json",
    "names.json",
    "blocks_estimate.json",
    "blocks_fields.vti",
];

static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Check, before any work is done, that `out_dir` may be exported into under `policy`.
/// Errors if it exists and is not a directory, or is a non-empty directory and
/// `policy.overwrite_existing` is false.
pub fn check_export_destination(out_dir: &Path, policy: ExportPolicy) -> Result<()> {
    match fs::symlink_metadata(out_dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
        Ok(md) => {
            if !md.is_dir() {
                return Err(BlocksError::InvalidParameter(format!(
                    "export destination '{}' exists and is not a directory",
                    out_dir.display()
                )));
            }
            if !policy.overwrite_existing && fs::read_dir(out_dir)?.next().is_some() {
                return Err(BlocksError::InvalidParameter(format!(
                    "export destination '{}' is a non-empty directory; refusing to write into it without the explicit overwrite flag",
                    out_dir.display()
                )));
            }
            Ok(())
        }
    }
}

/// True when both paths exist and name the same file (after resolving symlinks).
fn is_same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// Removes the staging directory unless the export committed.
struct StagingDir {
    path: PathBuf,
    committed: bool,
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Write a study bundle (see the module documentation for its files).
///
/// Equivalent to [`export_study_bundle_with_policy`] with the default [`ExportPolicy`]
/// (refuse a non-empty destination).
pub fn export_study_bundle(
    out_dir: &Path,
    grid: &BrickGrid,
    study: &StudySpec,
    estimates: EstimateScalars,
    confidence: ConfidenceReport,
    hotspots: &[Hotspot],
    options: ExportOptions<'_>,
) -> Result<StudyBundle> {
    export_study_bundle_with_policy(
        out_dir,
        grid,
        study,
        estimates,
        confidence,
        hotspots,
        options,
        ExportPolicy::default(),
    )
}

/// Write a study bundle (see the module documentation for its files). The bundle is for
/// inspection; no solver imports it.
///
/// Safety properties:
/// - the destination is checked against `policy` before anything is written;
/// - every file is first written into a fresh sibling staging directory and only moved into
///   place once the whole package has been produced, so a failed export leaves the destination
///   exactly as it was and never leaves a half-written package;
/// - when the source geometry already *is* the destination file (exporting back into the
///   directory the geometry was loaded from) it is left in place instead of being copied onto
///   itself, which would truncate it.
#[allow(clippy::too_many_arguments)]
pub fn export_study_bundle_with_policy(
    out_dir: &Path,
    grid: &BrickGrid,
    study: &StudySpec,
    estimates: EstimateScalars,
    confidence: ConfidenceReport,
    hotspots: &[Hotspot],
    options: ExportOptions<'_>,
    policy: ExportPolicy,
) -> Result<StudyBundle> {
    check_export_destination(out_dir, policy)?;

    let dir_name = out_dir
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            BlocksError::InvalidParameter(format!(
                "export destination '{}' has no usable final directory name",
                out_dir.display()
            ))
        })?;
    let parent = match out_dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    fs::create_dir_all(&parent)?;
    let stage_path = parent.join(format!(
        ".{dir_name}.blocks-tmp-{}-{}",
        std::process::id(),
        STAGING_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    // `create_dir` (not `create_dir_all`) so a pre-existing path is an error, never reused.
    fs::create_dir(&stage_path)?;
    let mut staging = StagingDir {
        path: stage_path.clone(),
        committed: false,
    };
    let stage = stage_path.as_path();

    // 1. Copy the source geometry file, or emit an ASCII STL voxel-surface proxy.
    let geometry_kind = if options.source_geometry_path.is_some() {
        BundleGeometryKind::SourceCopy
    } else {
        BundleGeometryKind::VoxelProxy
    };
    let geometry_filename = if let Some(src) = options.source_geometry_path {
        let fname = src
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                BlocksError::InvalidParameter(format!(
                    "source geometry path '{}' has no usable file name",
                    src.display()
                ))
            })?
            .to_string();
        if RESERVED_PACKAGE_FILES.contains(&fname.as_str()) {
            return Err(BlocksError::InvalidParameter(format!(
                "source geometry file name '{fname}' collides with a file the package writes itself"
            )));
        }
        if is_same_file(src, &out_dir.join(&fname)) {
            // Source and destination are the same file: leave it where it is.
        } else {
            fs::copy(src, stage.join(&fname))?;
        }
        fname
    } else {
        let fname = format!("{}.voxel_proxy.stl", sanitize_name(options.part_name));
        write_voxel_surface_stl(&stage.join(&fname), grid)?;
        fname
    };

    // 2. Write names.json with exact cut-cell geometric signatures.
    let names_manifest = extract_face_signatures(grid, &grid.regions);
    let names_str = serde_json::to_string_pretty(&names_manifest).map_err(|e| {
        BlocksError::InvalidParameter(format!("failed serializing names.json: {e}"))
    })?;
    fs::write(stage.join("names.json"), names_str)?;

    // 3. Write the optional field files (VTI on the dense grid, CSV per non-empty voxel).
    let mut fields = Vec::new();
    let mut field_files = Vec::new();
    if options.write_vti {
        let csv_columns = write_fields_csv(
            &stage.join("blocks_fields.csv"),
            grid,
            &options.extra_vti_fields,
        )?;
        let mut vti_fields = vec![
            "sdf_m [m]".to_string(),
            "volume_fraction [1]".to_string(),
            "region_id [1]".to_string(),
        ];
        vti_fields.extend(
            options
                .extra_vti_fields
                .iter()
                .map(|f| format!("{} [{}]", f.name, f.unit)),
        );
        field_files.push(BundleFieldFile {
            file: "blocks_fields.vti".into(),
            format: "vti".into(),
            fields: vti_fields,
        });
        field_files.push(BundleFieldFile {
            file: "blocks_fields.csv".into(),
            format: "csv".into(),
            fields: csv_columns,
        });
        write_vti_from_grid(
            &stage.join("blocks_fields.vti"),
            grid,
            &options.extra_vti_fields,
        )?;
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
    }

    // 4. Write blocks_estimate.json (study spec + estimates + ConfidenceReport + mesh controls).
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
    let est_str = serde_json::to_string_pretty(&estimate_doc).map_err(|e| {
        BlocksError::InvalidParameter(format!("failed serializing blocks_estimate.json: {e}"))
    })?;
    fs::write(stage.join("blocks_estimate.json"), est_str)?;

    // 5. Write design.json (the geometry manifest Blocks can reload) and bundle.json.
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
            geometry_kind: Some(geometry_kind),
            names_file: Some("names.json".into()),
            field_file: options.write_vti.then(|| "blocks_fields.vti".into()),
        }],
        interfaces: Vec::new(),
        fields,
        blocks_estimate: Some("blocks_estimate.json".into()),
    };
    let design_str = serde_json::to_string_pretty(&design_manifest).map_err(|e| {
        BlocksError::InvalidParameter(format!("failed serializing design.json: {e}"))
    })?;
    fs::write(stage.join("design.json"), design_str)?;

    let bundle_manifest = StudyBundleManifest {
        format: STUDY_BUNDLE_FORMAT_VERSION,
        bundle_kind: STUDY_BUNDLE_KIND.into(),
        purpose: STUDY_BUNDLE_PURPOSE.into(),
        name: design_manifest.name.clone(),
        provenance: design_manifest.provenance.clone(),
        estimate_file: "blocks_estimate.json".into(),
        geometry: BundleGeometry {
            file: geometry_filename.clone(),
            kind: geometry_kind,
            units: "m".into(),
            note: match geometry_kind {
                BundleGeometryKind::SourceCopy => {
                    "copy of the geometry file the model was loaded from".into()
                }
                BundleGeometryKind::VoxelProxy => format!(
                    "stair-stepped surface of the solid voxels at {} m voxel size; a visual proxy, not the design geometry",
                    grid.voxel_size
                ),
            },
        },
        field_files,
        names_file: "names.json".into(),
        design_file: "design.json".into(),
    };
    let bundle_str = serde_json::to_string_pretty(&bundle_manifest).map_err(|e| {
        BlocksError::InvalidParameter(format!("failed serializing bundle.json: {e}"))
    })?;
    fs::write(stage.join("bundle.json"), bundle_str)?;

    // 6. Commit: move the finished package into place.
    commit_staged_package(stage, out_dir, policy)?;
    staging.committed = true;

    Ok(StudyBundle {
        package_dir: out_dir.to_path_buf(),
        bundle_json: out_dir.join("bundle.json"),
        design_json: out_dir.join("design.json"),
        names_json: out_dir.join("names.json"),
        blocks_estimate_json: out_dir.join("blocks_estimate.json"),
        vti_file: options.write_vti.then(|| out_dir.join("blocks_fields.vti")),
        csv_file: options.write_vti.then(|| out_dir.join("blocks_fields.csv")),
        geometry_file: out_dir.join(geometry_filename),
        geometry_kind,
        mesh_controls_count,
        face_signatures_count: names_manifest.faces.len(),
    })
}

/// Move a fully written staging directory into its final place.
/// - destination absent: one atomic directory rename;
/// - destination present and empty: it is removed, then one atomic rename;
/// - destination present and non-empty (only with `overwrite_existing`): each staged file is
///   renamed over its namesake (atomic per file); other files in the destination are untouched.
fn commit_staged_package(stage: &Path, out_dir: &Path, policy: ExportPolicy) -> Result<()> {
    // Re-check: the destination may have changed while the package was being written.
    check_export_destination(out_dir, policy)?;
    match fs::symlink_metadata(out_dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            fs::rename(stage, out_dir)?;
        }
        Err(e) => return Err(e.into()),
        Ok(_) => {
            if fs::read_dir(out_dir)?.next().is_none() {
                fs::remove_dir(out_dir)?;
                fs::rename(stage, out_dir)?;
            } else {
                for entry in fs::read_dir(stage)? {
                    let entry = entry?;
                    fs::rename(entry.path(), out_dir.join(entry.file_name()))?;
                }
                fs::remove_dir(stage)?;
            }
        }
    }
    Ok(())
}

/// Merge a package that was exported to `staged_dir` into `final_dir`, replacing only the
/// package's own files, and return the package description re-pointed at `final_dir`.
///
/// For callers that exported to a fresh sibling directory first and now want to replace only
/// the bundle's own files in an existing destination.
pub fn merge_study_bundle(exported: &StudyBundle, final_dir: &Path) -> Result<StudyBundle> {
    let staged_dir = exported.package_dir.as_path();
    let policy = ExportPolicy {
        overwrite_existing: true,
    };
    check_export_destination(final_dir, policy)?;
    // If the geometry file in the staged package is a copy of a file that already lives at the
    // destination under the same name, the rename below simply replaces it with identical bytes.
    commit_staged_package(staged_dir, final_dir, policy)?;
    let repoint = |p: &Path| -> PathBuf {
        match p.strip_prefix(staged_dir) {
            Ok(rel) => final_dir.join(rel),
            Err(_) => p.to_path_buf(),
        }
    };
    Ok(StudyBundle {
        package_dir: final_dir.to_path_buf(),
        bundle_json: repoint(&exported.bundle_json),
        design_json: repoint(&exported.design_json),
        names_json: repoint(&exported.names_json),
        blocks_estimate_json: repoint(&exported.blocks_estimate_json),
        vti_file: exported.vti_file.as_deref().map(repoint),
        csv_file: exported.csv_file.as_deref().map(repoint),
        geometry_file: repoint(&exported.geometry_file),
        geometry_kind: exported.geometry_kind,
        mesh_controls_count: exported.mesh_controls_count,
        face_signatures_count: exported.face_signatures_count,
    })
}

/// Emit a closed ASCII STL of the faces of all solid voxels (`vol_frac >= 0.5`). This is the
/// `voxel_proxy` geometry: stair-stepped at voxel resolution, written when the model has no
/// source geometry file (for example an implicit SDF model).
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
    let mut out = String::from("solid blocks_voxel_proxy\n");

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
                        push_quad(
                            [-1.0, 0.0, 0.0],
                            [x0, y0, z0],
                            [x0, y0, z1],
                            [x0, y1, z1],
                            [x0, y1, z0],
                        );
                    }
                    if !is_solid(gx + 1, gy, gz) {
                        push_quad(
                            [1.0, 0.0, 0.0],
                            [x1, y0, z0],
                            [x1, y1, z0],
                            [x1, y1, z1],
                            [x1, y0, z1],
                        );
                    }
                    if !is_solid(gx, gy - 1, gz) {
                        push_quad(
                            [0.0, -1.0, 0.0],
                            [x0, y0, z0],
                            [x1, y0, z0],
                            [x1, y0, z1],
                            [x0, y0, z1],
                        );
                    }
                    if !is_solid(gx, gy + 1, gz) {
                        push_quad(
                            [0.0, 1.0, 0.0],
                            [x0, y1, z0],
                            [x0, y1, z1],
                            [x1, y1, z1],
                            [x1, y1, z0],
                        );
                    }
                    if !is_solid(gx, gy, gz - 1) {
                        push_quad(
                            [0.0, 0.0, -1.0],
                            [x0, y0, z0],
                            [x0, y1, z0],
                            [x1, y1, z0],
                            [x1, y0, z0],
                        );
                    }
                    if !is_solid(gx, gy, gz + 1) {
                        push_quad(
                            [0.0, 0.0, 1.0],
                            [x0, y0, z1],
                            [x1, y0, z1],
                            [x1, y1, z1],
                            [x0, y1, z1],
                        );
                    }
                }
            }
        }
    }
    out.push_str("endsolid blocks_voxel_proxy\n");
    fs::write(path, out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design_package::validate_package;
    use blocks_core::{
        EstimatedUncertainty, GeometryResolutionReport, Material, Physics, SolverSettings,
    };
    use blocks_geometry::MeshSource;
    use blocks_grid::DomainMode;

    fn unique_dir(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "blocks_estimate_{tag}_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn fixture() -> (BrickGrid, StudySpec, ConfidenceReport) {
        let mesh = MeshSource::unit_box_tagged([0.0, 0.0, 0.0], [0.04, 0.02, 0.01]);
        let grid = BrickGrid::build(&mesh, 0.005, DomainMode::SolidOnly).unwrap();
        let study = StudySpec {
            name: "s".into(),
            physics: Physics::SolidMechanics,
            solid_material: Some(Material::structural_steel()),
            fluid_material: None,
            features: vec![],
            settings: SolverSettings::default(),
        };
        let confidence = ConfidenceReport::from_evidence(
            EstimatedUncertainty {
                primary_field_pct: Some(5.0),
                peak_gradient_pct: Some(10.0),
                method: "test".into(),
            },
            GeometryResolutionReport {
                voxel_size_m: 0.005,
                active_bricks: grid.stats.active_bricks,
                active_voxels: grid.stats.interior_solid_voxels + grid.stats.cut_boundary_voxels,
                cut_voxels: grid.stats.cut_boundary_voxels,
                min_wall_voxels: Some(2.0),
                underresolved_regions: vec![],
            },
            vec![],
            vec![],
        );
        (grid, study, confidence)
    }

    fn export(out: &Path, source: Option<&Path>, policy: ExportPolicy) -> Result<StudyBundle> {
        let (grid, study, confidence) = fixture();
        export_study_bundle_with_policy(
            out,
            &grid,
            &study,
            EstimateScalars::default(),
            confidence,
            &[],
            ExportOptions {
                design_name: "d",
                part_name: "part",
                part_kind: PartKind::Combined,
                source_geometry_path: source,
                parameters: vec![],
                write_vti: true,
                extra_vti_fields: vec![],
            },
            policy,
        )
    }

    fn staging_leftovers(parent: &Path) -> Vec<String> {
        fs::read_dir(parent)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".blocks-tmp-"))
            .collect()
    }

    const OVERWRITE: ExportPolicy = ExportPolicy {
        overwrite_existing: true,
    };

    #[test]
    fn export_into_missing_or_empty_directory_succeeds_and_leaves_no_staging_dir() {
        let root = unique_dir("fresh");
        fs::create_dir_all(&root).unwrap();
        let missing = root.join("a/b/pkg");
        let exp = export(&missing, None, ExportPolicy::default()).unwrap();
        assert_eq!(exp.package_dir, missing);
        assert!(exp.design_json.exists() && exp.geometry_file.exists());
        assert!(exp.vti_file.as_ref().unwrap().exists());
        validate_package(&missing).unwrap();
        assert!(staging_leftovers(&root.join("a/b")).is_empty());

        let empty = root.join("empty");
        fs::create_dir_all(&empty).unwrap();
        export(&empty, None, ExportPolicy::default()).unwrap();
        validate_package(&empty).unwrap();
        assert!(staging_leftovers(&root).is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn export_refuses_non_empty_directory_without_the_flag_and_touches_nothing() {
        let root = unique_dir("nonempty");
        let out = root.join("pkg");
        fs::create_dir_all(&out).unwrap();
        fs::write(out.join("design.json"), "precious").unwrap();
        fs::write(out.join("notes.txt"), "keep me").unwrap();

        let err = export(&out, None, ExportPolicy::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-empty directory"), "{err}");
        assert_eq!(
            fs::read_to_string(out.join("design.json")).unwrap(),
            "precious"
        );
        assert_eq!(
            fs::read_to_string(out.join("notes.txt")).unwrap(),
            "keep me"
        );
        assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
        assert!(staging_leftovers(&root).is_empty());

        // With the explicit flag only the package's own files are replaced.
        export(&out, None, OVERWRITE).unwrap();
        validate_package(&out).unwrap();
        assert_eq!(
            fs::read_to_string(out.join("notes.txt")).unwrap(),
            "keep me"
        );
        assert!(staging_leftovers(&root).is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn export_refuses_a_destination_that_is_a_file() {
        let root = unique_dir("file");
        fs::create_dir_all(&root).unwrap();
        let out = root.join("not_a_dir");
        fs::write(&out, "x").unwrap();
        let err = export(&out, None, OVERWRITE).unwrap_err().to_string();
        assert!(err.contains("not a directory"), "{err}");
        assert_eq!(fs::read_to_string(&out).unwrap(), "x");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn same_directory_export_does_not_truncate_the_source_geometry() {
        let root = unique_dir("samedir");
        fs::create_dir_all(&root).unwrap();
        let src = root.join("bracket.stl");
        let original = "solid t\n  facet normal 0 0 1\n    outer loop\n      vertex 0 0 0\n      vertex 1 0 0\n      vertex 0 1 0\n    endloop\n  endfacet\nendsolid t\n";
        fs::write(&src, original).unwrap();

        // Without the flag the directory (which holds the source) is non-empty: refused, intact.
        assert!(export(&root, Some(&src), ExportPolicy::default()).is_err());
        assert_eq!(fs::read_to_string(&src).unwrap(), original);

        // With the flag the export succeeds and the source is byte-identical, not truncated.
        let exp = export(&root, Some(&src), OVERWRITE).unwrap();
        assert_eq!(exp.geometry_file, src);
        assert_eq!(fs::read_to_string(&src).unwrap(), original);
        let dm = validate_package(&root).unwrap();
        assert_eq!(dm.parts[0].geometry_file, "bracket.stl");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn source_geometry_from_elsewhere_is_copied() {
        let root = unique_dir("copy");
        fs::create_dir_all(&root).unwrap();
        let src = root.join("in.stl");
        fs::write(&src, "solid t\nendsolid t\n").unwrap();
        let out = root.join("pkg");
        let exp = export(&out, Some(&src), ExportPolicy::default()).unwrap();
        assert_eq!(
            fs::read_to_string(&exp.geometry_file).unwrap(),
            "solid t\nendsolid t\n"
        );
        assert!(src.exists());
        // A copied source file is labelled as such, in the result and in both manifests.
        assert_eq!(exp.geometry_kind, BundleGeometryKind::SourceCopy);
        let bundle: StudyBundleManifest =
            serde_json::from_str(&fs::read_to_string(&exp.bundle_json).unwrap()).unwrap();
        assert_eq!(bundle.bundle_kind, STUDY_BUNDLE_KIND);
        assert_eq!(bundle.geometry.kind, BundleGeometryKind::SourceCopy);
        assert_eq!(bundle.geometry.file, "in.stl");
        let formats: Vec<&str> = bundle
            .field_files
            .iter()
            .map(|f| f.format.as_str())
            .collect();
        assert_eq!(formats, vec!["vti", "csv"]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn fields_csv_has_a_units_line_a_header_and_one_row_per_non_empty_voxel() {
        let root = unique_dir("csv");
        fs::create_dir_all(&root).unwrap();
        let (grid, _, _) = fixture();
        let n = grid.vol_frac.len();
        let field = VtiField {
            name: "velocity_m_s".into(),
            role: "velocity".into(),
            unit: "m/s".into(),
            components: 3,
            values: (0..n * 3).map(|i| i as f32).collect(),
            default_value: 0.0,
        };
        let path = root.join("f.csv");
        let cols = write_fields_csv(&path, &grid, &[field]).unwrap();
        assert_eq!(cols[0], "x_m [m]");
        assert_eq!(cols.last().unwrap(), "velocity_m_s_z [m/s]");
        let text = fs::read_to_string(&path).unwrap();
        let mut lines = text.lines();
        assert!(lines.next().unwrap().starts_with("# units: x_m [m], "));
        assert_eq!(
            lines.next().unwrap(),
            "x_m,y_m,z_m,sdf_m,volume_fraction,region_id,velocity_m_s_x,velocity_m_s_y,velocity_m_s_z"
        );
        let rows: Vec<&str> = lines.collect();
        let non_empty = grid.vol_frac.iter().filter(|v| **v > 0.0).count();
        assert!(non_empty > 0);
        assert_eq!(rows.len(), non_empty);
        assert!(rows.iter().all(|r| r.split(',').count() == 9));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn source_named_like_a_package_file_is_rejected_and_staging_is_cleaned_up() {
        let root = unique_dir("reserved");
        fs::create_dir_all(&root).unwrap();
        let src = root.join("design.json");
        fs::write(&src, "{}").unwrap();
        let out = root.join("pkg");
        let err = export(&out, Some(&src), ExportPolicy::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("collides"), "{err}");
        assert!(!out.exists());
        assert!(staging_leftovers(&root).is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn merge_study_bundle_replaces_only_package_files() {
        let root = unique_dir("merge");
        fs::create_dir_all(&root).unwrap();
        let fin = root.join("final");
        fs::create_dir_all(&fin).unwrap();
        fs::write(fin.join("notes.txt"), "keep me").unwrap();
        fs::write(fin.join("design.json"), "old").unwrap();
        let staged = root.join(".final.stage");
        let exp = export(&staged, None, ExportPolicy::default()).unwrap();
        let merged = merge_study_bundle(&exp, &fin).unwrap();
        assert_eq!(merged.package_dir, fin);
        assert_eq!(merged.design_json, fin.join("design.json"));
        assert!(merged.geometry_file.starts_with(&fin) && merged.geometry_file.exists());
        assert!(!staged.exists());
        assert_eq!(
            fs::read_to_string(fin.join("notes.txt")).unwrap(),
            "keep me"
        );
        validate_package(&fin).unwrap();
        let _ = fs::remove_dir_all(&root);
    }
}
