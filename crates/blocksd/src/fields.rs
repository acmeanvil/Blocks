//! Result fields of a solved study: which exist, how they are listed in the capability
//! document, how a probe reports them, and the VTI export of all of them.
//!
//! The wire shapes are written down in `docs/06-architecture-specification.md` ("Result
//! fields") and published as JSON Schemas (`schemas/study-fields.schema.json`,
//! `schemas/exported-results.schema.json`).
//!
//! The engine is the single source of the field set: `blocks_core::capabilities()` lists the
//! `result_fields` of each physics, `Session::result_fields` lists the ones one solved study
//! has (so `safety_factor` is absent without a yield strength, and `mode_shape_<n>` appears
//! once per computed mode), and `Session::extract_field_f32` serves each by name. This module
//! adds no names of its own.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use blocks_core::BlocksError;
use blocks_engine::{FieldBuffer, ProbeQuery, ResultFieldKind, Session};
use serde::{Deserialize, Serialize};

use crate::paths::{ContainedOpError, PathDenied, WorkspaceRoots};

/// How the binary field route and the listing describe the `f32` layout.
pub const FIELD_ENCODING: &str = "f32-le; order=x-fastest; layout=interleaved";

/// File names written by [`export_results`].
pub const RESULTS_VTI: &str = "results.vti";
pub const RESULTS_JSON: &str = "results.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldKind {
    /// One value per voxel.
    Scalar,
    /// Three values (x, y, z) per voxel.
    Vector,
}

impl FieldKind {
    pub fn components(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vector => 3,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Vector => "vector",
        }
    }

    pub fn of_engine(kind: ResultFieldKind) -> Self {
        match kind {
            ResultFieldKind::Scalar => Self::Scalar,
            ResultFieldKind::Vector => Self::Vector,
        }
    }

    /// The kind of a buffer with `components` values per voxel, if it is one the wire knows.
    pub fn of_components(components: usize) -> Option<Self> {
        match components {
            1 => Some(Self::Scalar),
            3 => Some(Self::Vector),
            _ => None,
        }
    }
}

/// One entry of `result_fields` in the capability document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResultFieldInfo {
    /// Name used in `GET /v1/fields/<study_id>/<name>`. May contain the template `<n>`
    /// (numbered from 1) in the capability document; never in a per-study listing.
    pub name: String,
    /// SI unit (`1` for a dimensionless quantity).
    pub unit: String,
    pub kind: FieldKind,
    /// Short human-readable name.
    pub label: String,
    /// When the field exists: `always`, or the condition (a material property or a solve
    /// option) without which it is absent rather than filled.
    pub available: String,
}

/// Dense grid every field of one study is sampled on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FieldGrid {
    /// Voxel counts along x, y, z.
    pub dims: [u32; 3],
    /// Corner of voxel (0, 0, 0) in metres; its centre is half a voxel further in.
    pub origin_m: [f32; 3],
    pub voxel_size_m: f32,
}

/// One field that exists for a study.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct StudyField {
    pub name: String,
    pub unit: String,
    pub kind: FieldKind,
    pub label: String,
    /// Values per voxel: 1 for a scalar, 3 for a vector.
    pub components: usize,
    /// Smallest value over the voxels that have one (of the magnitude, for a vector);
    /// `null` when no voxel has a finite value.
    pub min: Option<f64>,
    /// Largest such value; `null` when no voxel has a finite value.
    pub max: Option<f64>,
}

/// Body of `GET /v1/fields/<study_id>` (RPC `list_fields`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct StudyFields {
    pub study_id: String,
    /// Physics tag of the study (`solid_mechanics`, `heat_transfer`, `fluid_flow`,
    /// `conjugate_heat_transfer`).
    pub physics: String,
    /// Fields that exist for this study; each is served by `GET /v1/fields/<study_id>/<name>`.
    pub fields: Vec<StudyField>,
    /// `null` when the study has no result field.
    pub grid: Option<FieldGrid>,
    /// Layout of the binary field route: always [`FIELD_ENCODING`].
    pub encoding: String,
}

fn grid_of(fb: &FieldBuffer) -> FieldGrid {
    FieldGrid {
        dims: fb.dims,
        origin_m: fb.origin_m,
        voxel_size_m: fb.voxel_size_m,
    }
}

/// Physics tag of a solved study. An empty probe is the cheapest way to learn it.
fn physics_tag(sess: &Session, study_id: &str) -> Result<String, BlocksError> {
    let physics = sess.probe(study_id, ProbeQuery::default())?.physics;
    Ok(serde_json::to_value(physics)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default())
}

/// The fields the engine lists for a solved study, as wire rows.
fn study_field_rows(sess: &Session, study_id: &str) -> Result<Vec<StudyField>, BlocksError> {
    Ok(sess
        .result_fields(study_id)?
        .into_iter()
        .map(|f| StudyField {
            name: f.name,
            unit: f.unit,
            kind: FieldKind::of_engine(f.kind),
            label: f.label,
            components: f.components,
            min: f.min,
            max: f.max,
        })
        .collect())
}

/// Which result fields exist for a solved study (see the module documentation).
pub fn list_study_fields(sess: &Session, study_id: &str) -> Result<StudyFields, BlocksError> {
    let physics = physics_tag(sess, study_id)?;
    let fields = study_field_rows(sess, study_id)?;
    // Every field of a study is sampled on the same dense grid; one extraction gives it.
    let grid = match fields.first() {
        Some(f) => Some(grid_of(&sess.extract_field_f32(study_id, &f.name)?)),
        None => None,
    };
    Ok(StudyFields {
        study_id: study_id.to_string(),
        physics,
        fields,
        grid,
        encoding: FIELD_ENCODING.into(),
    })
}

/// One exported field, with the range of the values written.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExportedField {
    pub name: String,
    pub unit: String,
    pub kind: FieldKind,
    pub label: String,
    pub components: usize,
    /// Smallest value over the voxels that have one (for a vector: smallest magnitude), as
    /// the field listing reports it; `null` when no voxel has a finite value. Voxels without
    /// a value are written with the engine's fill value and do not count.
    pub min: Option<f64>,
    /// Largest such value (for a vector: largest magnitude).
    pub max: Option<f64>,
}

/// Result of [`export_results`], and the content of `results.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExportedResults {
    pub study_id: String,
    pub physics: String,
    /// Always `vti`.
    pub format: String,
    pub grid: FieldGrid,
    pub fields: Vec<ExportedField>,
    /// Absolute path of the directory written.
    pub out_dir: PathBuf,
    /// Absolute path of the VTK XML ImageData file.
    pub vti_file: PathBuf,
    /// Absolute path of the JSON index (this document).
    pub index_file: PathBuf,
}

/// A checked destination for [`export_results`].
#[derive(Clone, Debug)]
pub struct ResultsDestination {
    pub out_dir: PathBuf,
    pub overwrite: bool,
}

/// Containment and the overwrite rule for a results export: `out_dir` must resolve inside a
/// workspace root, and an existing `results.vti` / `results.json` there is only replaced with
/// `overwrite`. Other files in the directory are never touched.
pub fn contain_results_export(
    roots: &WorkspaceRoots,
    out_dir: &Path,
    overwrite: bool,
) -> Result<ResultsDestination, ContainedOpError> {
    let resolved = roots.resolve_for_output(out_dir, "out_dir")?;
    let dest = ResultsDestination {
        out_dir: resolved,
        overwrite,
    };
    check_results_destination(&dest)?;
    Ok(dest)
}

fn check_results_destination(dest: &ResultsDestination) -> Result<(), ContainedOpError> {
    if dest.out_dir.exists() && !dest.out_dir.is_dir() {
        return Err(PathDenied(format!(
            "out_dir: '{}' exists and is not a directory",
            dest.out_dir.display()
        ))
        .into());
    }
    if !dest.overwrite {
        for file in [RESULTS_VTI, RESULTS_JSON] {
            let p = dest.out_dir.join(file);
            if p.exists() {
                return Err(ContainedOpError::Engine(BlocksError::InvalidParameter(
                    format!(
                        "'{}' already exists; pass overwrite to replace it",
                        p.display()
                    ),
                )));
            }
        }
    }
    Ok(())
}

/// A field must be finite everywhere before it is written.
fn check_finite(fb: &FieldBuffer) -> Result<(), BlocksError> {
    if fb.data.iter().any(|v| !v.is_finite()) {
        return Err(BlocksError::NonFiniteResult(format!(
            "field '{}' contains a non-finite value; it was not exported",
            fb.field_name
        )));
    }
    Ok(())
}

fn xml_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// VTK XML ImageData with one ascii `CellData` array per field. Each `DataArray` carries the
/// field's SI unit in a `unit` attribute (VTK readers ignore attributes they do not know).
fn render_vti(grid: &FieldGrid, fields: &[(ExportedField, FieldBuffer)]) -> String {
    let [nx, ny, nz] = grid.dims;
    let h = grid.voxel_size_m;
    let total: usize = fields.iter().map(|(_, fb)| fb.data.len()).sum();
    let mut xml = String::with_capacity(total * 12 + 1024);
    let _ = writeln!(xml, r#"<?xml version="1.0"?>"#);
    let _ = writeln!(
        xml,
        r#"<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">"#
    );
    let _ = writeln!(
        xml,
        r#"  <ImageData WholeExtent="0 {nx} 0 {ny} 0 {nz}" Origin="{} {} {}" Spacing="{h} {h} {h}">"#,
        grid.origin_m[0], grid.origin_m[1], grid.origin_m[2]
    );
    let _ = writeln!(xml, r#"    <Piece Extent="0 {nx} 0 {ny} 0 {nz}">"#);
    let first_scalar = fields
        .iter()
        .find(|(f, _)| f.kind == FieldKind::Scalar)
        .map(|(f, _)| xml_attr(&f.name));
    let first_vector = fields
        .iter()
        .find(|(f, _)| f.kind == FieldKind::Vector)
        .map(|(f, _)| xml_attr(&f.name));
    let mut open = String::from("      <CellData");
    if let Some(s) = first_scalar {
        let _ = write!(open, r#" Scalars="{s}""#);
    }
    if let Some(v) = first_vector {
        let _ = write!(open, r#" Vectors="{v}""#);
    }
    let _ = writeln!(xml, "{open}>");
    for (f, fb) in fields {
        let _ = writeln!(
            xml,
            r#"        <DataArray type="Float32" Name="{}" NumberOfComponents="{}" unit="{}" format="ascii">"#,
            xml_attr(&f.name),
            f.components,
            xml_attr(&f.unit)
        );
        // One voxel per line keeps a vector's components together and lines short.
        for chunk in fb.data.chunks(f.components.max(1)) {
            xml.push_str("          ");
            for (k, v) in chunk.iter().enumerate() {
                if k > 0 {
                    xml.push(' ');
                }
                let _ = write!(xml, "{v}");
            }
            xml.push('\n');
        }
        let _ = writeln!(xml, "        </DataArray>");
    }
    let _ = writeln!(xml, "      </CellData>");
    let _ = writeln!(xml, "    </Piece>");
    let _ = writeln!(xml, "  </ImageData>");
    let _ = writeln!(xml, "</VTKFile>");
    xml
}

/// Write every result field of a solved study to `<out_dir>/results.vti`, with
/// `<out_dir>/results.json` naming each field, its unit and its range. Both files are written
/// under temporary names and renamed into place, so a failed export leaves no partial file
/// under the final names. A study without any result field is refused.
pub fn export_results(
    sess: &Session,
    study_id: &str,
    dest: &ResultsDestination,
) -> Result<ExportedResults, ContainedOpError> {
    check_results_destination(dest)?;
    let physics = physics_tag(sess, study_id).map_err(ContainedOpError::Engine)?;
    let mut fields: Vec<(ExportedField, FieldBuffer)> = Vec::new();
    for row in study_field_rows(sess, study_id).map_err(ContainedOpError::Engine)? {
        let fb = sess
            .extract_field_f32(study_id, &row.name)
            .map_err(ContainedOpError::Engine)?;
        check_finite(&fb).map_err(ContainedOpError::Engine)?;
        let expected = fb.dims.iter().map(|d| *d as usize).product::<usize>() * row.components;
        if fb.components != row.components || fb.data.len() != expected {
            return Err(ContainedOpError::Engine(BlocksError::SolverFailure(
                format!(
                    "field '{}' has {} values of {} components but its grid needs {expected} of {}",
                    row.name,
                    fb.data.len(),
                    fb.components,
                    row.components
                ),
            )));
        }
        fields.push((
            ExportedField {
                name: row.name,
                unit: row.unit,
                kind: row.kind,
                label: row.label,
                components: row.components,
                min: row.min,
                max: row.max,
            },
            fb,
        ));
    }
    let Some((_, first)) = fields.first() else {
        return Err(ContainedOpError::Engine(BlocksError::InvalidParameter(
            format!("study '{study_id}' has no result field to export"),
        )));
    };
    let grid = grid_of(first);
    if let Some((f, _)) = fields.iter().find(|(_, fb)| grid_of(fb) != grid) {
        return Err(ContainedOpError::Engine(BlocksError::SolverFailure(
            format!(
                "field '{}' is on a different grid from the others; nothing was exported",
                f.name
            ),
        )));
    }

    std::fs::create_dir_all(&dest.out_dir).map_err(|e| ContainedOpError::Engine(e.into()))?;
    let vti_file = dest.out_dir.join(RESULTS_VTI);
    let index_file = dest.out_dir.join(RESULTS_JSON);
    let exported = ExportedResults {
        study_id: study_id.to_string(),
        physics,
        format: "vti".into(),
        grid: grid.clone(),
        fields: fields.iter().map(|(f, _)| f.clone()).collect(),
        out_dir: dest.out_dir.clone(),
        vti_file: vti_file.clone(),
        index_file: index_file.clone(),
    };
    let index = serde_json::to_string_pretty(&exported).map_err(|e| {
        ContainedOpError::Engine(BlocksError::SolverFailure(format!(
            "cannot serialise the results index: {e}"
        )))
    })?;
    let write = |final_path: &Path, content: &str| -> std::io::Result<()> {
        let tmp = final_path.with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&tmp, content)?;
        std::fs::rename(&tmp, final_path).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
    };
    write(&vti_file, &render_vti(&grid, &fields))
        .and_then(|()| write(&index_file, &(index + "\n")))
        .map_err(|e| ContainedOpError::Engine(e.into()))?;
    Ok(exported)
}

/// One array read back from a results `.vti`.
#[derive(Clone, Debug, PartialEq)]
pub struct VtiArray {
    pub name: String,
    pub unit: String,
    pub components: usize,
    pub values: Vec<f32>,
}

/// A results `.vti` read back by [`read_results_vti`].
#[derive(Clone, Debug, PartialEq)]
pub struct VtiFile {
    pub grid: FieldGrid,
    pub arrays: Vec<VtiArray>,
}

fn attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!(" {key}=\"");
    let start = tag.find(&pat)? + pat.len();
    let end = tag[start..].find('"')? + start;
    Some(&tag[start..end])
}

fn unescape(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Read a file written by [`export_results`] (ascii ImageData `CellData` arrays; this is not
/// a general VTK reader). Used to check an export by reading it back.
pub fn read_results_vti(path: &Path) -> Result<VtiFile, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let image_start = text.find("<ImageData").ok_or("no <ImageData> element")?;
    let image_tag = &text[image_start..];
    let image_tag = &image_tag[..image_tag.find('>').ok_or("unterminated <ImageData>")?];
    let nums = |key: &str| -> Result<Vec<f64>, String> {
        attr(image_tag, key)
            .ok_or_else(|| format!("<ImageData> has no {key}"))?
            .split_whitespace()
            .map(|t| {
                t.parse::<f64>()
                    .map_err(|e| format!("bad number '{t}' in {key}: {e}"))
            })
            .collect()
    };
    let extent = nums("WholeExtent")?;
    let origin = nums("Origin")?;
    let spacing = nums("Spacing")?;
    if extent.len() != 6 || origin.len() != 3 || spacing.len() != 3 {
        return Err("WholeExtent, Origin or Spacing has the wrong number of values".into());
    }
    let grid = FieldGrid {
        dims: [extent[1] as u32, extent[3] as u32, extent[5] as u32],
        origin_m: [origin[0] as f32, origin[1] as f32, origin[2] as f32],
        voxel_size_m: spacing[0] as f32,
    };
    let cells = grid.dims.iter().map(|d| *d as usize).product::<usize>();
    let mut arrays = Vec::new();
    let mut rest = &text[image_start..];
    while let Some(start) = rest.find("<DataArray") {
        let after = &rest[start..];
        let tag_end = after.find('>').ok_or("unterminated <DataArray>")?;
        let tag = &after[..tag_end];
        let body_end = after.find("</DataArray>").ok_or("unterminated DataArray")?;
        let name = unescape(attr(tag, "Name").ok_or("DataArray without Name")?);
        let components: usize = attr(tag, "NumberOfComponents")
            .ok_or("DataArray without NumberOfComponents")?
            .parse()
            .map_err(|e| format!("bad NumberOfComponents: {e}"))?;
        let unit = unescape(
            attr(tag, "unit").ok_or_else(|| format!("DataArray '{name}' has no unit attribute"))?,
        );
        let values = after[tag_end + 1..body_end]
            .split_whitespace()
            .map(|t| {
                t.parse::<f32>()
                    .map_err(|e| format!("bad value '{t}' in '{name}': {e}"))
            })
            .collect::<Result<Vec<f32>, String>>()?;
        if values.len() != cells * components {
            return Err(format!(
                "array '{name}' has {} values; {} cells x {components} components expected",
                values.len(),
                cells
            ));
        }
        arrays.push(VtiArray {
            name,
            unit,
            components,
            values,
        });
        rest = &after[body_end..];
    }
    Ok(VtiFile { grid, arrays })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vti_round_trips_scalars_vectors_and_units() {
        let grid = FieldGrid {
            dims: [2, 1, 2],
            origin_m: [0.5, -1.0, 0.25],
            voxel_size_m: 0.125,
        };
        let buffer = |name: &str, unit: &str, components: usize, data: Vec<f32>| FieldBuffer {
            field_name: name.into(),
            unit: unit.into(),
            origin_m: grid.origin_m,
            voxel_size_m: grid.voxel_size_m,
            dims: grid.dims,
            components,
            data,
        };
        let exported = |name: &str, unit: &str, kind: FieldKind| ExportedField {
            name: name.into(),
            unit: unit.into(),
            kind,
            label: name.into(),
            components: kind.components(),
            min: None,
            max: None,
        };
        let scalar = vec![1.5f32, -2.25, 1.0e-7, 3.4e12];
        let vector: Vec<f32> = (0..12).map(|i| i as f32 * 0.1 - 0.3).collect();
        let fields = vec![
            (
                exported("pressure_pa", "Pa", FieldKind::Scalar),
                buffer("pressure_pa", "Pa", 1, scalar.clone()),
            ),
            (
                exported("velocity", "m/s", FieldKind::Vector),
                buffer("velocity", "m/s", 3, vector.clone()),
            ),
        ];
        let dir = std::env::temp_dir().join(format!("blocksd_vti_rt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.vti");
        std::fs::write(&path, render_vti(&grid, &fields)).unwrap();
        let back = read_results_vti(&path).unwrap();
        assert_eq!(back.grid, grid);
        assert_eq!(back.arrays.len(), 2);
        assert_eq!(back.arrays[0].unit, "Pa");
        assert_eq!(back.arrays[0].values, scalar);
        assert_eq!(back.arrays[1].unit, "m/s");
        assert_eq!(back.arrays[1].components, 3);
        assert_eq!(back.arrays[1].values, vector);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_non_finite_field_is_refused_not_exported() {
        let fb = FieldBuffer {
            field_name: "f".into(),
            unit: "Pa".into(),
            origin_m: [0.0; 3],
            voxel_size_m: 1.0,
            dims: [2, 1, 1],
            components: 1,
            data: vec![1.0, f32::NAN],
        };
        assert!(matches!(
            check_finite(&fb),
            Err(BlocksError::NonFiniteResult(_))
        ));
    }
}
