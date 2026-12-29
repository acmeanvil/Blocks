//! Lossless `Sprint <-> Blocks` `EntityRef` semantic tag and indexed-mesh interop
//! matching `Sprint/docs/suite-interop-and-roadmap.md` Sections 2.1 & 2.2.

use std::collections::BTreeMap;

use blocks_core::{
    BlocksError, ConfidenceReport, Feature, FeatureRegion, FeatureType, Hotspot, Material, Physics,
    Result, SolverSettings, StudySpec,
};
use blocks_geometry::MeshSource;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SprintUnits {
    #[serde(default = "default_mm")]
    pub length: String,
    #[serde(default = "default_n")]
    pub force: String,
    #[serde(default = "default_mpa")]
    pub stress: String,
}

fn default_mm() -> String {
    "mm".into()
}
fn default_n() -> String {
    "N".into()
}
fn default_mpa() -> String {
    "MPa".into()
}

impl Default for SprintUnits {
    fn default() -> Self {
        Self {
            length: default_mm(),
            force: default_n(),
            stress: default_mpa(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SprintMaterialSpec {
    pub name: String,
    #[serde(rename = "E_mpa")]
    pub e_mpa: f64,
    pub nu: f64,
    pub rho_kg_m3: f64,
    #[serde(default)]
    pub yield_mpa: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SprintBcSpec {
    pub id: String,
    #[serde(rename = "type", alias = "kind")]
    pub bc_type: String,
    pub targets: Vec<String>,
    #[serde(default)]
    pub force_n: Option<[f64; 3]>,
    #[serde(default)]
    pub pressure_mpa: Option<f64>,
    #[serde(default)]
    pub pressure_pa: Option<f64>,
    #[serde(default)]
    pub displacement_mm: Option<[f64; 3]>,
    #[serde(default)]
    pub values: BTreeMap<String, f64>,
}

/// Sprint's `EntityRef`-anchored semantic tag manifest (`schema_version: "0.1"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SprintTagManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default)]
    pub units: SprintUnits,
    #[serde(default)]
    pub materials: BTreeMap<String, SprintMaterialSpec>,
    #[serde(default)]
    pub boundary_conditions: Vec<SprintBcSpec>,
}

fn default_schema_version() -> String {
    "0.1".into()
}

/// Watertight face-tagged triangle stream sent from Sprint to Blocks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SprintMeshPayload {
    /// Vertex positions in `units` (`mm` by default if `vertices_in_mm` is true, else `m`).
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    /// Per-triangle `face_pick_id` (`1..=N`, `0` untagged).
    pub face_pick_ids: Vec<u16>,
    /// Maps `face_pick_id` -> persistent Sprint `EntityRef` (e.g. `1 -> "b1:F09"`).
    pub face_id_to_entity_ref: BTreeMap<u16, String>,
    #[serde(default = "default_true")]
    pub vertices_in_mm: bool,
}

fn default_true() -> bool {
    true
}

/// Compact hotspot summary mapped back to Sprint `EntityRef` face IDs (`sprint_verify(mode="blocks")`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SprintHotspotSummary {
    pub rank: usize,
    pub stress_mpa: f64,
    pub position_mm: [f32; 3],
    pub entity_ref: Option<String>,
    pub region_name: Option<String>,
}

/// Response returned to Sprint's WebGPU viewport & `sprint_verify(mode="blocks")` tool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SprintVerifyResponse {
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub study_id: Option<String>,
    pub max_stress_mpa: f64,
    pub min_safety_factor: Option<f64>,
    pub max_disp_mm: f64,
    pub solve_time_ms: f64,
    pub hotspots: Vec<SprintHotspotSummary>,
    pub confidence: ConfidenceReport,
    /// Optional shared-memory descriptor ID for zero-copy WebGPU scalar-field overlay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shm_field_id: Option<String>,
}

/// Convert Sprint's indexed face-tagged triangle mesh into a SI `MeshSource` preserving `EntityRef`s.
pub fn sprint_mesh_to_geometry(payload: &SprintMeshPayload) -> Result<MeshSource> {
    let scale = if payload.vertices_in_mm { 1e-3f32 } else { 1.0f32 };
    let vertices: Vec<[f32; 3]> = payload
        .vertices
        .iter()
        .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
        .collect();

    let regions: Vec<FeatureRegion> = payload
        .face_id_to_entity_ref
        .iter()
        .map(|(&id, eref)| FeatureRegion {
            id,
            name: eref.clone(),
            entity_ref: Some(eref.clone()),
        })
        .collect();

    MeshSource::from_indexed(
        &vertices,
        &payload.indices,
        Some(&payload.face_pick_ids),
        regions,
    )
}

/// Convert Sprint's `EntityRef` tag manifest (mm/MPa/N) into a canonical SI `StudySpec`.
pub fn sprint_manifest_to_study_spec(
    name: impl Into<String>,
    manifest: &SprintTagManifest,
    settings: SolverSettings,
) -> Result<StudySpec> {
    let solid_material = manifest
        .materials
        .values()
        .next()
        .map(|m| {
            Material::from_sprint_mpa(m.name.clone(), m.e_mpa, m.nu, m.rho_kg_m3, m.yield_mpa)
        })
        .unwrap_or_else(Material::aluminum_6061_t6);

    let mut features = Vec::with_capacity(manifest.boundary_conditions.len());
    for bc in &manifest.boundary_conditions {
        let ftype = FeatureType::from_name_or_sprint_alias(&bc.bc_type).ok_or_else(|| {
            BlocksError::UnsupportedFeature {
                physics: "solid_mechanics".into(),
                feature: bc.bc_type.clone(),
            }
        })?;
        let mut values = bc.values.clone();
        if let Some([fx, fy, fz]) = bc.force_n {
            values.insert("x".into(), fx);
            values.insert("y".into(), fy);
            values.insert("z".into(), fz);
        }
        if let Some(p_mpa) = bc.pressure_mpa {
            values.insert("p".into(), p_mpa * 1e6);
        } else if let Some(p_pa) = bc.pressure_pa {
            values.insert("p".into(), p_pa);
        }
        if let Some([dx, dy, dz]) = bc.displacement_mm {
            let lscale = if manifest.units.length == "mm" {
                1e-3
            } else {
                1.0
            };
            values.insert("x".into(), dx * lscale);
            values.insert("y".into(), dy * lscale);
            values.insert("z".into(), dz * lscale);
        }
        features.push(Feature {
            id: bc.id.clone(),
            feature_type: ftype,
            targets: bc.targets.clone(),
            values,
        });
    }

    let spec = StudySpec {
        name: name.into(),
        physics: Physics::SolidMechanics,
        solid_material: Some(solid_material),
        fluid_material: None,
        features,
        settings,
    };
    spec.validate()?;
    Ok(spec)
}

/// Convert SI hotspots into Sprint mm/MPa hotspot summaries.
pub fn hotspots_to_sprint(hotspots: &[Hotspot]) -> Vec<SprintHotspotSummary> {
    hotspots
        .iter()
        .map(|h| SprintHotspotSummary {
            rank: h.rank,
            stress_mpa: h.value_si * 1e-6,
            position_mm: [
                h.position_m[0] * 1e3,
                h.position_m[1] * 1e3,
                h.position_m[2] * 1e3,
            ],
            entity_ref: h.entity_ref.clone(),
            region_name: h.region_name.clone(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adr0101::{load_design_package_mesh, validate_package};
    use crate::estimate::{ExportOptions, EstimateScalars, export_puzzle_handoff};
    use blocks_core::{
        ConfidenceGrade, EstimatedUncertainty, GeometryResolutionReport, ReadyForPuzzle,
    };
    use blocks_geometry::GeometrySource;
    use blocks_grid::{BrickGrid, DomainMode};

    #[test]
    fn adr0101_roundtrip_and_sprint_translation_preserve_all_bcs_and_hotspots() {
        let sprint_json = r#"{
          "schema_version": "0.1",
          "units": { "length": "mm", "force": "N", "stress": "MPa" },
          "materials": {
            "b1": { "name": "6061-T6 Aluminum", "E_mpa": 68900, "nu": 0.33, "rho_kg_m3": 2700, "yield_mpa": 276 }
          },
          "boundary_conditions": [
            { "id": "bc_fixed_base", "type": "fixed_support", "targets": ["b1:F01"] },
            { "id": "bc_bore_load", "type": "bearing_load", "targets": ["b1:F02"], "force_n": [0, 0, -500] }
          ]
        }"#;
        let manifest: SprintTagManifest = serde_json::from_str(sprint_json).unwrap();
        let study =
            sprint_manifest_to_study_spec("sprint_bracket", &manifest, SolverSettings::default())
                .unwrap();
        assert_eq!(study.features.len(), 2);
        assert_eq!(study.features[0].feature_type, FeatureType::Fixed);
        assert_eq!(study.features[1].feature_type, FeatureType::Force);
        assert_eq!(study.features[1].values.get("z"), Some(&-500.0));
        assert!((study.solid_material.as_ref().unwrap().youngs_modulus_pa.unwrap() - 68.9e9).abs() < 1.0);

        let box_mesh = MeshSource::unit_box_tagged([0.0, 0.0, 0.0], [0.04, 0.02, 0.01]);
        let grid = BrickGrid::build(&box_mesh, 0.005, DomainMode::SolidOnly).unwrap();

        let hotspots = vec![Hotspot {
            rank: 1,
            quantity: "von_mises_pa".into(),
            value_si: 185.0e6,
            position_m: [0.002, 0.01, 0.009],
            suggested_refine_radius_m: 0.008,
            region_id: 1,
            region_name: Some("x_min".into()),
            entity_ref: Some("b1:F01".into()),
        }];
        let confidence = ConfidenceReport {
            overall_grade: ConfidenceGrade::BallparkReliable,
            estimated_uncertainty: EstimatedUncertainty {
                primary_field_pct: Some(5.2),
                peak_gradient_pct: Some(12.0),
                method: "two_level_gmg".into(),
            },
            geometry_resolution: GeometryResolutionReport {
                voxel_size_m: 0.005,
                active_bricks: grid.stats.active_bricks,
                active_voxels: grid.stats.interior_solid_voxels + grid.stats.cut_boundary_voxels,
                cut_voxels: grid.stats.cut_boundary_voxels,
                min_wall_voxels: Some(2.0),
                underresolved_regions: vec![],
            },
            physics_flags: vec![],
            omitted_physics: vec![],
            ready_for_puzzle: ReadyForPuzzle {
                recommended: true,
                reason: "Design in ballpark".into(),
            },
        };

        let tmp = std::env::temp_dir().join("blocks_puzzle_adr0101_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let exported = export_puzzle_handoff(
            &tmp,
            &grid,
            &study,
            EstimateScalars {
                max_displacement_m: Some(1.42e-3),
                peak_von_mises_pa: Some(185.0e6),
                min_safety_factor: Some(1.49),
                ..Default::default()
            },
            confidence,
            &hotspots,
            ExportOptions {
                design_name: "bracket_v1",
                part_name: "bracket",
                part_kind: crate::adr0101::PartKind::Combined,
                source_geometry_path: None,
                parameters: vec![crate::adr0101::DesignParameter {
                    name: "thickness".into(),
                    value: 10.0,
                    unit: "mm".into(),
                }],
                write_vti: true,
                extra_vti_fields: vec![],
            },
        )
        .unwrap();

        assert_eq!(exported.mesh_controls_count, 1);
        assert_eq!(exported.face_signatures_count, 6);
        assert!(exported.vti_file.as_ref().unwrap().exists());

        // Validate & reload through ADR 0101 reader.
        let dm = validate_package(&tmp).unwrap();
        assert_eq!(dm.format, 1);
        assert_eq!(dm.parts.len(), 1);
        let (_dm2, names, mesh) = load_design_package_mesh(&tmp).unwrap();
        assert_eq!(names.unwrap().faces.len(), 6);
        assert!(mesh.bounds().size()[0] > 0.03);

        // Verify Puzzle BallControl JSON matches Puzzle's extra="forbid" Pydantic schema exactly.
        let est_json = std::fs::read_to_string(&exported.blocks_estimate_json).unwrap();
        let est_val: serde_json::Value = serde_json::from_str(&est_json).unwrap();
        let ctrl = &est_val["mesh_controls"][0];
        assert_eq!(ctrl["kind"], "ball");
        assert!(ctrl["centre"].is_array());
        assert_eq!(ctrl["radius"]["unit"], "m");
        assert_eq!(ctrl["size"]["unit"], "m");
        assert_eq!(est_val["study_spec"]["features"].as_array().unwrap().len(), 2);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
