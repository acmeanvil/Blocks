//! Machine-readable description of what Blocks solves: feature types per physics with the SI
//! unit of every value, solver options, geometry sources, the material library and the units
//! of every reported quantity.
//!
//! Everything here is generated from the tables the solvers validate against
//! (`ir::FEATURE_RULES`, `materials::material_library`), so a client that reads
//! `capabilities()` can never be told something `StudySpec::validate` disagrees with.

use serde::{Deserialize, Serialize};

use crate::ir::{
    DOMAIN_FACE_NAMES, FEATURE_RULES, FeatureTarget, FeatureType, MAX_MODAL_MODES, Physics,
};
use crate::materials::{MATERIAL_PROPERTY_UNITS, MaterialEntry, material_library};
use crate::units as u;

/// Version of the [`Capabilities`] JSON shape.
pub const CAPABILITIES_SCHEMA_VERSION: &str = "1";

/// One value key of a feature.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueCapability {
    pub key: String,
    /// SI unit the number is read in.
    pub unit: String,
    /// `true` when the key must be present.
    pub required: bool,
    pub description: String,
}

/// One feature type accepted for a physics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureCapability {
    #[serde(rename = "type")]
    pub feature_type: FeatureType,
    pub values: Vec<ValueCapability>,
    /// At least one of these keys must be present (empty when there is no such requirement).
    pub at_least_one_of: Vec<String>,
    /// What `targets` name: `region`, `domain_face` or `none`.
    pub target: FeatureTarget,
    pub notes: String,
}

/// Which material slots a physics needs and which properties each must carry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaterialRequirement {
    /// `solid_material` or `fluid_material`.
    pub slot: String,
    pub required_properties: Vec<String>,
}

/// Whether a result field has one value per voxel or a 3-vector per voxel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultFieldKind {
    Scalar,
    Vector,
}

impl ResultFieldKind {
    /// Values stored per voxel: 1 for a scalar, 3 for a vector.
    pub fn components(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vector => 3,
        }
    }
}

/// One result field a solved study of a physics can serve (field extraction and probe).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultFieldCapability {
    /// Field name. A name containing `<n>` is a template: the concrete names are `..._1`,
    /// `..._2`, ... (for example `mode_shape_<n>`, one per computed mode).
    pub name: String,
    /// SI unit of the values.
    pub unit: String,
    pub kind: ResultFieldKind,
    /// Plain-language name for a legend or a menu.
    pub label: String,
    /// When the field exists: `always`, or the condition (a material property or a solve
    /// option) without which it is absent rather than filled.
    pub available: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicsCapability {
    pub physics: Physics,
    pub features: Vec<FeatureCapability>,
    pub materials: Vec<MaterialRequirement>,
    /// Result fields a solved study of this physics serves. Names here are the names field
    /// extraction and probe use.
    #[serde(default)]
    pub result_fields: Vec<ResultFieldCapability>,
}

/// One per-solve option (a field of the engine's `SolveOptions`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverOptionCapability {
    pub key: String,
    /// `bool`, `integer` or `number`.
    pub kind: String,
    /// SI unit for numeric options (`1` for counts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// Largest accepted value, when the option is capped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<u64>,
    /// Physics the option has an effect on.
    pub physics: Vec<Physics>,
    pub notes: String,
}

/// One geometry source kind (the `kind` tag of the engine's `GeometrySourceSpec`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometrySourceCapability {
    pub kind: String,
    /// `true` when a model loaded from this source exposes named regions a feature can target.
    pub named_regions: bool,
    /// Where the region names come from.
    pub regions: String,
    /// Length unit of the coordinates the source is given in.
    pub length_unit: String,
}

/// Unit of one reported quantity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantityUnit {
    /// Field name as it appears in JSON (for hotspots: the `quantity` string).
    pub field: String,
    pub unit: String,
}

/// Units of everything Blocks reports, grouped by where the field appears.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultUnits {
    /// `SolveSummary.estimates`.
    pub estimates: Vec<QuantityUnit>,
    /// Other numeric fields of `SolveSummary` and its `confidence` report.
    pub summary: Vec<QuantityUnit>,
    /// `Hotspot.value_si`, keyed by `Hotspot.quantity`, plus the other hotspot fields.
    pub hotspot: Vec<QuantityUnit>,
    /// Probe point and region results.
    pub probe: Vec<QuantityUnit>,
    /// Volumetric fields returned by field extraction, keyed by field name.
    pub fields: Vec<QuantityUnit>,
    /// Numeric fields of a material.
    pub material: Vec<QuantityUnit>,
    /// Numeric fields of `ModelSummary` and geometry requests.
    pub geometry: Vec<QuantityUnit>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Capabilities {
    /// Always [`CAPABILITIES_SCHEMA_VERSION`].
    pub schema_version: String,
    pub physics: Vec<PhysicsCapability>,
    pub solver_options: Vec<SolverOptionCapability>,
    pub geometry_sources: Vec<GeometrySourceCapability>,
    /// Names a `domain_face` target may take.
    pub domain_faces: Vec<String>,
    pub materials: Vec<MaterialEntry>,
    pub units: ResultUnits,
}

fn qu(field: &str, unit: &str) -> QuantityUnit {
    QuantityUnit {
        field: field.to_string(),
        unit: unit.to_string(),
    }
}

/// Units of the scalar estimates (`SolveSummary.estimates`).
pub const ESTIMATE_UNITS: [(&str, &str); 14] = [
    ("max_displacement_m", u::METRE),
    ("peak_von_mises_pa", u::PASCAL),
    ("min_safety_factor", u::DIMENSIONLESS),
    ("mass_kg", u::KILOGRAM),
    ("modal_frequencies_hz", u::HERTZ),
    ("min_temperature_k", u::KELVIN),
    ("max_temperature_k", u::KELVIN),
    ("total_heat_flow_w", u::WATT),
    ("pressure_drop_pa", u::PASCAL),
    ("drag_force_n", u::NEWTON),
    ("drag_coefficient", u::DIMENSIONLESS),
    ("max_velocity_m_s", u::METRE_PER_SECOND),
    ("max_mach", u::DIMENSIONLESS),
    ("solve_time_ms", u::MILLISECOND),
];

/// Units of `Hotspot.value_si` by `Hotspot.quantity`.
pub const HOTSPOT_QUANTITY_UNITS: [(&str, &str); 3] = [
    ("von_mises_pa", u::PASCAL),
    ("temperature_k", u::KELVIN),
    ("velocity_mag_m_s", u::METRE_PER_SECOND),
];

/// Units of the volumetric fields by field name (`mode_shape_<n>` stands for `mode_shape_1`,
/// `mode_shape_2`, ...).
pub const FIELD_UNITS: [(&str, &str); 11] = [
    (FIELD_VON_MISES, u::PASCAL),
    (FIELD_DISPLACEMENT, u::METRE),
    (FIELD_DISPLACEMENT_MAGNITUDE, u::METRE),
    (FIELD_SAFETY_FACTOR, u::DIMENSIONLESS),
    (FIELD_MODE_SHAPE_TEMPLATE, u::DIMENSIONLESS),
    (FIELD_TEMPERATURE, u::KELVIN),
    (FIELD_HEAT_FLUX_MAGNITUDE, u::WATT_PER_SQUARE_METRE),
    (FIELD_VELOCITY, u::METRE_PER_SECOND),
    (FIELD_VELOCITY_MAGNITUDE, u::METRE_PER_SECOND),
    (FIELD_PRESSURE, u::PASCAL),
    (FIELD_SDF, u::METRE),
];

// Result field names. The four that existed before the result-field table keep their
// unit-suffixed names; the others use the plain contract names.
pub const FIELD_VON_MISES: &str = "von_mises_pa";
pub const FIELD_DISPLACEMENT: &str = "displacement";
pub const FIELD_DISPLACEMENT_MAGNITUDE: &str = "displacement_magnitude";
pub const FIELD_SAFETY_FACTOR: &str = "safety_factor";
/// Template name; the concrete fields are [`MODE_SHAPE_PREFIX`] followed by the 1-based mode.
pub const FIELD_MODE_SHAPE_TEMPLATE: &str = "mode_shape_<n>";
pub const MODE_SHAPE_PREFIX: &str = "mode_shape_";
pub const FIELD_TEMPERATURE: &str = "temperature_k";
pub const FIELD_HEAT_FLUX_MAGNITUDE: &str = "heat_flux_magnitude";
pub const FIELD_VELOCITY: &str = "velocity";
pub const FIELD_VELOCITY_MAGNITUDE: &str = "velocity_mag_m_s";
pub const FIELD_PRESSURE: &str = "pressure_pa";
/// Geometry field (signed distance), served for every study; not a result.
pub const FIELD_SDF: &str = "sdf_m";

/// 1-based mode number of a concrete mode-shape field name (`mode_shape_3` -> `3`).
pub fn mode_shape_index(field_name: &str) -> Option<usize> {
    let n = field_name.strip_prefix(MODE_SHAPE_PREFIX)?;
    if n.is_empty() || n.starts_with('0') || !n.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    n.parse().ok()
}

/// Result fields of a physics: `(name, unit, kind, label, available)`.
pub fn result_fields(physics: Physics) -> Vec<ResultFieldCapability> {
    use ResultFieldKind::{Scalar, Vector};
    let rows: &[(&str, &str, ResultFieldKind, &str, &str)] = match physics {
        Physics::SolidMechanics => &[
            (
                FIELD_VON_MISES,
                u::PASCAL,
                Scalar,
                "Von Mises stress",
                "always",
            ),
            (
                FIELD_DISPLACEMENT,
                u::METRE,
                Vector,
                "Displacement",
                "always",
            ),
            (
                FIELD_DISPLACEMENT_MAGNITUDE,
                u::METRE,
                Scalar,
                "Displacement magnitude",
                "always",
            ),
            (
                FIELD_SAFETY_FACTOR,
                u::DIMENSIONLESS,
                Scalar,
                "Safety factor against yield",
                "only when the solid material has a yield strength",
            ),
            (
                FIELD_MODE_SHAPE_TEMPLATE,
                u::DIMENSIONLESS,
                Vector,
                "Mode shape (largest displacement scaled to 1)",
                "one per mode computed with the solve option modal_modes > 0; each mode's convergence is in the solve summary",
            ),
        ],
        Physics::HeatTransfer => &[
            (
                FIELD_TEMPERATURE,
                u::KELVIN,
                Scalar,
                "Temperature",
                "always",
            ),
            (
                FIELD_HEAT_FLUX_MAGNITUDE,
                u::WATT_PER_SQUARE_METRE,
                Scalar,
                "Heat flux magnitude",
                "always",
            ),
        ],
        Physics::FluidFlow => &[
            (
                FIELD_VELOCITY,
                u::METRE_PER_SECOND,
                Vector,
                "Velocity",
                "always",
            ),
            (
                FIELD_VELOCITY_MAGNITUDE,
                u::METRE_PER_SECOND,
                Scalar,
                "Velocity magnitude",
                "always",
            ),
            (FIELD_PRESSURE, u::PASCAL, Scalar, "Pressure", "always"),
        ],
        Physics::ConjugateHeatTransfer => &[
            (
                FIELD_TEMPERATURE,
                u::KELVIN,
                Scalar,
                "Temperature",
                "always",
            ),
            (
                FIELD_VELOCITY,
                u::METRE_PER_SECOND,
                Vector,
                "Velocity",
                "always",
            ),
            (
                FIELD_VELOCITY_MAGNITUDE,
                u::METRE_PER_SECOND,
                Scalar,
                "Velocity magnitude",
                "always",
            ),
            (FIELD_PRESSURE, u::PASCAL, Scalar, "Pressure", "always"),
        ],
    };
    rows.iter()
        .map(
            |&(name, unit, kind, label, available)| ResultFieldCapability {
                name: name.to_string(),
                unit: unit.to_string(),
                kind,
                label: label.to_string(),
                available: available.to_string(),
            },
        )
        .collect()
}

/// SI unit of `Hotspot.value_si` for a hotspot `quantity`, or `None` for an unknown quantity.
pub fn hotspot_quantity_unit(quantity: &str) -> Option<&'static str> {
    HOTSPOT_QUANTITY_UNITS
        .iter()
        .find(|(q, _)| *q == quantity)
        .map(|(_, unit)| *unit)
}

/// SI unit of a volumetric field by name, or `None` for an unknown field.
pub fn field_unit(field_name: &str) -> Option<&'static str> {
    let key = if mode_shape_index(field_name).is_some() {
        FIELD_MODE_SHAPE_TEMPLATE
    } else {
        field_name
    };
    FIELD_UNITS
        .iter()
        .find(|(f, _)| *f == key)
        .map(|(_, unit)| *unit)
}

/// SI unit of an estimate scalar by field name, or `None` for an unknown field.
pub fn estimate_unit(field_name: &str) -> Option<&'static str> {
    ESTIMATE_UNITS
        .iter()
        .find(|(f, _)| *f == field_name)
        .map(|(_, unit)| *unit)
}

/// `(slot, required properties)` per physics; mirrors `StudySpec::validate`.
pub(crate) fn material_requirements(
    physics: Physics,
) -> &'static [(&'static str, &'static [&'static str])] {
    match physics {
        Physics::SolidMechanics => &[(
            "solid_material",
            &["youngs_modulus_pa", "poissons_ratio", "density_kg_m3"],
        )],
        Physics::HeatTransfer => &[(
            "solid_material",
            &["thermal_conductivity_w_mk", "density_kg_m3"],
        )],
        Physics::FluidFlow => &[(
            "fluid_material",
            &["dynamic_viscosity_pa_s", "density_kg_m3"],
        )],
        Physics::ConjugateHeatTransfer => &[
            (
                "solid_material",
                &["thermal_conductivity_w_mk", "density_kg_m3"],
            ),
            (
                "fluid_material",
                &[
                    "thermal_conductivity_w_mk",
                    "specific_heat_j_kgk",
                    "dynamic_viscosity_pa_s",
                    "density_kg_m3",
                ],
            ),
        ],
    }
}

/// `(kind, named_regions, where the region names come from, length unit)` for every geometry
/// source kind. The engine checks this list against its `GeometrySourceSpec` in a test.
pub const GEOMETRY_SOURCES: [(&str, bool, &str, &str); 8] = [
    (
        "rhai",
        true,
        "one region per entry of `features` (a feature SDF tags the surface within 0.75 voxel of its zero level that faces the same way, within about 45 degrees); none when `features` is empty",
        "model units; `world_to_model_scale` converts metres to them (1000 for a millimetre script)",
    ),
    (
        "stl_file",
        true,
        "bounding-box face selectors x_min, x_max, y_min, y_max, z_min, z_max (surface within 0.75 voxel of that face of the mesh's bounding box and facing that way, within about 45 degrees)",
        "file units times `unit_scale` gives metres (0.001 for a millimetre STL)",
    ),
    (
        "three_mf_file",
        true,
        "one region per 3MF object name, overridden near the bounding box by the selectors x_min, x_max, y_min, y_max, z_min, z_max (surface within 0.75 voxel of that face and facing that way)",
        "the 3MF `unit` attribute (millimetre when absent)",
    ),
    (
        "design_package",
        true,
        "the selections named in the package's names.json",
        "as declared by the package",
    ),
    (
        "sprint_mesh",
        true,
        "one region per Sprint face tag (entity_ref)",
        "millimetre (Sprint mesh payload)",
    ),
    (
        "box",
        true,
        "the six faces x_min, x_max, y_min, y_max, z_min, z_max",
        "m",
    ),
    ("sphere", false, "none", "m"),
    ("cylinder", false, "none", "m"),
];

/// Everything Blocks accepts and reports, with units. See the module documentation.
pub fn capabilities() -> Capabilities {
    let physics = Physics::ALL
        .iter()
        .map(|&physics| PhysicsCapability {
            physics,
            features: FEATURE_RULES
                .iter()
                .filter(|r| r.physics == physics)
                .map(|r| FeatureCapability {
                    feature_type: r.feature_type,
                    values: r
                        .values
                        .iter()
                        .map(|v| ValueCapability {
                            key: v.key.to_string(),
                            unit: v.unit.to_string(),
                            required: v.required,
                            description: v.description.to_string(),
                        })
                        .collect(),
                    at_least_one_of: r.any_of.iter().map(|k| k.to_string()).collect(),
                    target: r.target,
                    notes: r.notes.to_string(),
                })
                .collect(),
            materials: material_requirements(physics)
                .iter()
                .map(|(slot, props)| MaterialRequirement {
                    slot: slot.to_string(),
                    required_properties: props.iter().map(|p| p.to_string()).collect(),
                })
                .collect(),
            result_fields: result_fields(physics),
        })
        .collect();

    let option = |key: &str,
                  kind: &str,
                  unit: Option<&str>,
                  max: Option<u64>,
                  physics: &[Physics],
                  notes: &str| SolverOptionCapability {
        key: key.to_string(),
        kind: kind.to_string(),
        unit: unit.map(str::to_string),
        max,
        physics: physics.to_vec(),
        notes: notes.to_string(),
    };
    let flow = [Physics::FluidFlow, Physics::ConjugateHeatTransfer];
    let solver_options = vec![
        option(
            "voxel_size_m",
            "number",
            Some(u::METRE),
            None,
            &Physics::ALL,
            "Voxel edge length for this run; overrides the study setting. Must be finite and > 0.",
        ),
        option(
            "modal_modes",
            "integer",
            Some(u::DIMENSIONLESS),
            Some(MAX_MODAL_MODES as u64),
            &[Physics::SolidMechanics],
            "Number of lowest natural frequencies to compute after the static solve (0 = none).",
        ),
        option(
            "fluid_max_steps",
            "integer",
            Some(u::DIMENSIONLESS),
            None,
            &flow,
            "Lattice-Boltzmann step cap (>= 1). Without it the budget covers three flow-through times, capped at 20000 steps.",
        ),
        option(
            "fluid_sequenced",
            "bool",
            None,
            None,
            &flow,
            "Seed the flow from a solve on a grid twice as coarse.",
        ),
        option(
            "enable_sbm",
            "bool",
            None,
            None,
            &[Physics::SolidMechanics, Physics::HeatTransfer],
            "Shifted-boundary correction for curved Dirichlet boundaries (CPU only).",
        ),
        option(
            "enable_agfem",
            "bool",
            None,
            None,
            &[Physics::SolidMechanics],
            "Aggregated cut-cell elasticity (CPU only).",
        ),
        option(
            "refine_hotspots",
            "integer",
            Some(u::DIMENSIONLESS),
            None,
            &[Physics::SolidMechanics],
            "Re-solve this many of the top stress hotspots on a local patch at half the voxel size (0 = off; at most the number of hotspots found).",
        ),
    ];

    let geometry_sources = GEOMETRY_SOURCES
        .iter()
        .map(
            |&(kind, named_regions, regions, length_unit)| GeometrySourceCapability {
                kind: kind.to_string(),
                named_regions,
                regions: regions.to_string(),
                length_unit: length_unit.to_string(),
            },
        )
        .collect();

    let units = ResultUnits {
        estimates: ESTIMATE_UNITS.iter().map(|(f, un)| qu(f, un)).collect(),
        summary: vec![
            qu("voxel_size_m", u::METRE),
            qu("active_bricks", u::DIMENSIONLESS),
            qu("active_voxels", u::DIMENSIONLESS),
            qu("fluid_viscosity_ratio", u::DIMENSIONLESS),
            qu("fluid_physical_reynolds", u::DIMENSIONLESS),
            qu("fluid_effective_reynolds", u::DIMENSIONLESS),
            qu("modes.frequency_hz", u::HERTZ),
            qu("modes.residual", u::DIMENSIONLESS),
            qu("reaction_force_n", u::NEWTON),
            qu("applied_force_n", u::NEWTON),
            qu("interpreted_features.resolved_area_m2", u::SQUARE_METRE),
            qu("interpreted_features.targets.area_m2", u::SQUARE_METRE),
            qu(
                "confidence.estimated_uncertainty.primary_field_pct",
                u::PERCENT,
            ),
            qu(
                "confidence.estimated_uncertainty.peak_gradient_pct",
                u::PERCENT,
            ),
            qu("confidence.geometry_resolution.voxel_size_m", u::METRE),
            qu(
                "confidence.geometry_resolution.min_wall_voxels",
                u::DIMENSIONLESS,
            ),
        ],
        hotspot: HOTSPOT_QUANTITY_UNITS
            .iter()
            .map(|(f, un)| qu(f, un))
            .chain([
                qu("position_m", u::METRE),
                qu("suggested_refine_radius_m", u::METRE),
            ])
            .collect(),
        probe: vec![
            qu("position_m", u::METRE),
            qu("sdf_m", u::METRE),
            qu("displacement_m", u::METRE),
            qu("von_mises_pa", u::PASCAL),
            qu("safety_factor", u::DIMENSIONLESS),
            qu("temperature_k", u::KELVIN),
            qu("velocity_m_s", u::METRE_PER_SECOND),
            qu("pressure_pa", u::PASCAL),
            qu("heat_flux_w_m2", u::WATT_PER_SQUARE_METRE),
            qu("fields.value", "the unit given in the same `fields` row"),
            qu("voxel_count", u::DIMENSIONLESS),
            qu("max_von_mises_pa", u::PASCAL),
            qu("avg_temperature_k", u::KELVIN),
            qu("max_temperature_k", u::KELVIN),
        ],
        fields: FIELD_UNITS.iter().map(|(f, un)| qu(f, un)).collect(),
        material: MATERIAL_PROPERTY_UNITS
            .iter()
            .map(|(f, un)| qu(f, un))
            .collect(),
        geometry: vec![
            qu("bounds_min_m", u::METRE),
            qu("bounds_max_m", u::METRE),
            qu("recommended_voxel_size_m", u::METRE),
            qu("min_m", u::METRE),
            qu("max_m", u::METRE),
            qu("center_m", u::METRE),
            qu("radius_m", u::METRE),
            qu("half_height_m", u::METRE),
            qu("regions.area_m2", u::SQUARE_METRE),
        ],
    };

    Capabilities {
        schema_version: CAPABILITIES_SCHEMA_VERSION.to_string(),
        physics,
        solver_options,
        geometry_sources,
        domain_faces: DOMAIN_FACE_NAMES.iter().map(|f| f.to_string()).collect(),
        materials: material_library(),
        units,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::ir::{Feature, SolverSettings, StudySpec};
    use crate::materials::Material;

    /// Smallest valid feature of this capability entry: every required key, the first key of
    /// an `at_least_one_of` group, and a target of the right kind.
    fn minimal_feature(cap: &FeatureCapability, id: &str, face: &str) -> Feature {
        let mut values = BTreeMap::new();
        for v in cap.values.iter().filter(|v| v.required) {
            values.insert(v.key.clone(), 300.0);
        }
        if let Some(first) = cap.at_least_one_of.first() {
            values.insert(first.clone(), 300.0);
        }
        let targets = match cap.target {
            FeatureTarget::Region => vec!["some_region".to_string()],
            FeatureTarget::DomainFace => vec![face.to_string()],
            FeatureTarget::None => Vec::new(),
        };
        Feature {
            id: id.to_string(),
            feature_type: cap.feature_type,
            targets,
            values,
        }
    }

    fn spec(physics: Physics, features: Vec<Feature>) -> StudySpec {
        StudySpec {
            name: "cap".into(),
            physics,
            solid_material: Some(Material::aluminum_6061_t6()),
            fluid_material: Some(Material::air_20c()),
            features,
            settings: SolverSettings::default(),
        }
    }

    #[test]
    fn every_listed_feature_type_validates_and_every_unlisted_one_is_rejected() {
        let caps = capabilities();
        assert_eq!(caps.schema_version, "1");
        assert_eq!(caps.physics.len(), Physics::ALL.len());
        for pc in &caps.physics {
            let listed: Vec<FeatureType> = pc.features.iter().map(|f| f.feature_type).collect();
            assert!(!listed.is_empty(), "{:?} lists no feature", pc.physics);
            for cap in &pc.features {
                let f = minimal_feature(cap, "f", "x_min");
                f.validate(pc.physics).unwrap_or_else(|e| {
                    panic!(
                        "{:?}/{:?} is listed but rejected: {e}",
                        pc.physics, cap.feature_type
                    )
                });
                // Every listed unit is read back by the interpretation helper.
                let vals = f.values_with_units(pc.physics).unwrap();
                for v in &vals {
                    let listed_unit = &cap.values.iter().find(|c| c.key == v.key).unwrap().unit;
                    assert_eq!(&v.unit, listed_unit);
                }
                // A key that is not listed is rejected.
                let mut bad = f.clone();
                bad.values.insert("not_a_key".into(), 1.0);
                assert!(bad.validate(pc.physics).is_err());
                // A required key that is missing is rejected.
                for req in cap.values.iter().filter(|v| v.required) {
                    let mut missing = f.clone();
                    missing.values.remove(&req.key);
                    assert!(
                        missing.validate(pc.physics).is_err(),
                        "{:?}/{:?} accepted without '{}'",
                        pc.physics,
                        cap.feature_type,
                        req.key
                    );
                }
                if cap.target != FeatureTarget::None {
                    let mut untargeted = f.clone();
                    untargeted.targets.clear();
                    assert!(untargeted.validate(pc.physics).is_err());
                }
            }
            for t in FeatureType::ALL {
                if listed.contains(&t) {
                    continue;
                }
                let f = Feature {
                    id: "u".into(),
                    feature_type: t,
                    targets: vec!["x_min".into()],
                    values: BTreeMap::new(),
                };
                let e = f.validate(pc.physics).unwrap_err();
                assert_eq!(
                    e.code(),
                    "unsupported_feature",
                    "{:?}/{t:?} is not listed but was not rejected as unsupported",
                    pc.physics
                );
            }
        }
    }

    #[test]
    fn a_whole_study_built_from_the_capabilities_validates_for_every_physics() {
        let caps = capabilities();
        for pc in &caps.physics {
            let mut features = Vec::new();
            for (i, cap) in pc.features.iter().enumerate() {
                let face = if cap.feature_type == FeatureType::PressureOutlet {
                    "x_max"
                } else {
                    "x_min"
                };
                features.push(minimal_feature(cap, &format!("f{i}"), face));
            }
            spec(pc.physics, features)
                .validate()
                .unwrap_or_else(|e| panic!("{:?}: {e}", pc.physics));
            // The listed material requirements are the ones validation enforces.
            for req in &pc.materials {
                for prop in &req.required_properties {
                    if prop == "density_kg_m3" {
                        continue;
                    }
                    let mut s = spec(pc.physics, Vec::new());
                    let slot = if req.slot == "solid_material" {
                        s.solid_material.as_mut().unwrap()
                    } else {
                        s.fluid_material.as_mut().unwrap()
                    };
                    // Aluminium has no viscosity and air no modulus: start from a full set.
                    *slot = Material {
                        name: "full".into(),
                        youngs_modulus_pa: Some(1e9),
                        poissons_ratio: Some(0.3),
                        density_kg_m3: 1000.0,
                        yield_strength_pa: Some(1e6),
                        thermal_conductivity_w_mk: Some(1.0),
                        specific_heat_j_kgk: Some(1000.0),
                        thermal_expansion_1_k: Some(1e-5),
                        dynamic_viscosity_pa_s: Some(1e-3),
                    };
                    let mut v = serde_json::to_value(&*slot).unwrap();
                    v.as_object_mut()
                        .unwrap()
                        .insert(prop.clone(), serde_json::Value::Null);
                    *slot = serde_json::from_value(v).unwrap();
                    let msg = s.validate().unwrap_err().to_string();
                    assert!(
                        msg.contains(prop.as_str()),
                        "{:?}/{prop}: {msg}",
                        pc.physics
                    );
                }
            }
        }
    }

    #[test]
    fn every_physics_lists_its_result_fields_with_units_kinds_and_labels() {
        let caps = capabilities();
        let names = |p: Physics| -> Vec<String> {
            caps.physics
                .iter()
                .find(|pc| pc.physics == p)
                .unwrap()
                .result_fields
                .iter()
                .map(|f| f.name.clone())
                .collect()
        };
        assert_eq!(
            names(Physics::SolidMechanics),
            [
                "von_mises_pa",
                "displacement",
                "displacement_magnitude",
                "safety_factor",
                "mode_shape_<n>"
            ]
        );
        assert_eq!(
            names(Physics::HeatTransfer),
            ["temperature_k", "heat_flux_magnitude"]
        );
        assert_eq!(
            names(Physics::FluidFlow),
            ["velocity", "velocity_mag_m_s", "pressure_pa"]
        );
        assert_eq!(
            names(Physics::ConjugateHeatTransfer),
            [
                "temperature_k",
                "velocity",
                "velocity_mag_m_s",
                "pressure_pa"
            ]
        );
        for pc in &caps.physics {
            for f in &pc.result_fields {
                assert!(!f.label.is_empty() && !f.available.is_empty());
                // The unit table and the per-physics table never disagree.
                assert_eq!(
                    field_unit(&f.name.replace("<n>", "1")),
                    Some(f.unit.as_str())
                );
            }
        }
        let v = serde_json::to_value(&caps).unwrap();
        let disp = &v["physics"][0]["result_fields"][1];
        assert_eq!(disp["name"], "displacement");
        assert_eq!(disp["unit"], "m");
        assert_eq!(disp["kind"], "vector");
        assert_eq!(disp["label"], "Displacement");
        assert_eq!(v["physics"][0]["result_fields"][0]["kind"], "scalar");
        assert_eq!(ResultFieldKind::Vector.components(), 3);
    }

    #[test]
    fn names_units_and_json_shape_are_stable() {
        for p in Physics::ALL {
            assert_eq!(serde_json::to_value(p).unwrap(), p.as_str());
        }
        for t in FeatureType::ALL {
            assert_eq!(serde_json::to_value(t).unwrap(), t.as_str());
            assert_eq!(FeatureType::from_name_or_sprint_alias(t.as_str()), Some(t));
        }
        let caps = capabilities();
        let v = serde_json::to_value(&caps).unwrap();
        assert_eq!(v["schema_version"], "1");
        let solid = &v["physics"][0];
        assert_eq!(solid["physics"], "solid_mechanics");
        let pressure = solid["features"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["type"] == "pressure")
            .unwrap();
        assert_eq!(pressure["target"], "region");
        assert_eq!(pressure["values"][0]["key"], "p");
        assert_eq!(pressure["values"][0]["unit"], "Pa");
        assert_eq!(pressure["values"][0]["required"], true);
        let inlet = v["physics"][2]["features"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["type"] == "velocity_inlet")
            .unwrap();
        assert_eq!(inlet["target"], "domain_face");
        let gravity = solid["features"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["type"] == "gravity")
            .unwrap();
        assert_eq!(gravity["target"], "none");
        for key in [
            "enable_agfem",
            "enable_sbm",
            "modal_modes",
            "refine_hotspots",
        ] {
            assert!(
                caps.solver_options.iter().any(|o| o.key == key),
                "missing solver option {key}"
            );
        }
        let modal = caps
            .solver_options
            .iter()
            .find(|o| o.key == "modal_modes")
            .unwrap();
        assert_eq!(modal.max, Some(MAX_MODAL_MODES as u64));
        assert!(
            caps.geometry_sources
                .iter()
                .any(|g| g.kind == "stl_file" && g.named_regions)
        );
        assert!(
            caps.geometry_sources
                .iter()
                .any(|g| g.kind == "sphere" && !g.named_regions)
        );
        assert_eq!(caps.domain_faces.len(), 6);
        assert_eq!(caps.materials.len(), 6);
        // Round trip.
        let back: Capabilities = serde_json::from_value(v).unwrap();
        assert_eq!(back, caps);
        assert_eq!(hotspot_quantity_unit("von_mises_pa"), Some("Pa"));
        assert_eq!(field_unit("mode_shape_3"), Some("1"));
        assert_eq!(field_unit("mode_shape_0"), None);
        assert_eq!(field_unit("mode_shape_x"), None);
        assert_eq!(mode_shape_index("mode_shape_12"), Some(12));
        assert_eq!(field_unit("temperature_k"), Some("K"));
        assert_eq!(estimate_unit("pressure_drop_pa"), Some("Pa"));
        assert_eq!(estimate_unit("nope"), None);
        // Every value key of every feature has a non-empty unit.
        for pc in &caps.physics {
            for f in &pc.features {
                for val in &f.values {
                    assert!(!val.unit.is_empty() && !val.description.is_empty());
                }
            }
        }
    }
}
