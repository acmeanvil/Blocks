use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{BlocksError, Result};
use crate::materials::Material;

/// Physics domains supported by Blocks (names match Puzzle's catalog keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Physics {
    SolidMechanics,
    HeatTransfer,
    FluidFlow,
    ConjugateHeatTransfer,
}

/// Boundary condition & load types using Puzzle's exact `catalog.py` identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureType {
    // solid_mechanics
    Fixed,
    Displacement,
    Symmetry,
    Antisymmetry,
    Force,
    Pressure,
    Traction,
    Gravity,
    Acceleration,
    Rotation,
    BodyForce,
    BodyTemperature,
    // heat_transfer
    Temperature,
    HeatFlux,
    Convection,
    HeatGeneration,
    // fluid_flow
    VelocityInlet,
    MassFlowInlet,
    PressureOutlet,
    Wall,
}

impl Physics {
    /// Every physics Blocks solves.
    pub const ALL: [Physics; 4] = [
        Physics::SolidMechanics,
        Physics::HeatTransfer,
        Physics::FluidFlow,
        Physics::ConjugateHeatTransfer,
    ];

    /// Canonical snake_case name (identical to the serde representation).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SolidMechanics => "solid_mechanics",
            Self::HeatTransfer => "heat_transfer",
            Self::FluidFlow => "fluid_flow",
            Self::ConjugateHeatTransfer => "conjugate_heat_transfer",
        }
    }
}

impl FeatureType {
    /// Every feature type the IR can name (not all are solved; see [`crate::capabilities()`]).
    pub const ALL: [FeatureType; 20] = [
        Self::Fixed,
        Self::Displacement,
        Self::Symmetry,
        Self::Antisymmetry,
        Self::Force,
        Self::Pressure,
        Self::Traction,
        Self::Gravity,
        Self::Acceleration,
        Self::Rotation,
        Self::BodyForce,
        Self::BodyTemperature,
        Self::Temperature,
        Self::HeatFlux,
        Self::Convection,
        Self::HeatGeneration,
        Self::VelocityInlet,
        Self::MassFlowInlet,
        Self::PressureOutlet,
        Self::Wall,
    ];

    /// Canonical snake_case name (identical to the serde representation).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Displacement => "displacement",
            Self::Symmetry => "symmetry",
            Self::Antisymmetry => "antisymmetry",
            Self::Force => "force",
            Self::Pressure => "pressure",
            Self::Traction => "traction",
            Self::Gravity => "gravity",
            Self::Acceleration => "acceleration",
            Self::Rotation => "rotation",
            Self::BodyForce => "body_force",
            Self::BodyTemperature => "body_temperature",
            Self::Temperature => "temperature",
            Self::HeatFlux => "heat_flux",
            Self::Convection => "convection",
            Self::HeatGeneration => "heat_generation",
            Self::VelocityInlet => "velocity_inlet",
            Self::MassFlowInlet => "mass_flow_inlet",
            Self::PressureOutlet => "pressure_outlet",
            Self::Wall => "wall",
        }
    }

    /// Parses either a canonical Puzzle feature name or a Sprint semantic tag alias.
    pub fn from_name_or_sprint_alias(name: &str) -> Option<Self> {
        match name {
            "fixed" | "fixed_support" | "pinned_support" => Some(Self::Fixed),
            "displacement" | "frictionless_support" => Some(Self::Displacement),
            "symmetry" => Some(Self::Symmetry),
            "antisymmetry" => Some(Self::Antisymmetry),
            "force" | "force_load" | "bearing_load" => Some(Self::Force),
            "pressure" => Some(Self::Pressure),
            "traction" => Some(Self::Traction),
            "gravity" => Some(Self::Gravity),
            "acceleration" => Some(Self::Acceleration),
            "rotation" => Some(Self::Rotation),
            "body_force" => Some(Self::BodyForce),
            "body_temperature" => Some(Self::BodyTemperature),
            "temperature" => Some(Self::Temperature),
            "heat_flux" => Some(Self::HeatFlux),
            "convection" => Some(Self::Convection),
            "heat_generation" => Some(Self::HeatGeneration),
            "velocity_inlet" => Some(Self::VelocityInlet),
            "mass_flow_inlet" => Some(Self::MassFlowInlet),
            "pressure_outlet" => Some(Self::PressureOutlet),
            "wall" => Some(Self::Wall),
            _ => None,
        }
    }
}

/// Named boundary/body region linking geometry (Clay feature, Sprint `EntityRef`, or Puzzle selection)
/// to voxel `region_id` tags. `id == 0` is reserved for untagged wall/interior.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureRegion {
    /// Compact 1-based region tag stored per voxel (`0` = untagged).
    pub id: u16,
    /// Human / Puzzle selection name (e.g., `"bolt_hole_1"`, `"mount_face"`).
    pub name: String,
    /// Optional persistent Sprint `EntityRef` (e.g., `"b1:F08"`, `"occ_housing/b1:F11"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_ref: Option<String>,
}

/// A boundary condition or body load attached to one or more named selections.
/// All scalar values are in SI units. The unit of every key, per physics and feature type, is
/// listed by [`crate::capabilities()`] (for example `force.x` [N], `pressure.p` [Pa],
/// `temperature.T` [K], `convection.h` [W/(m^2*K)], `velocity_inlet.U` [m/s]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Feature {
    pub id: String,
    #[serde(rename = "type")]
    pub feature_type: FeatureType,
    /// Target region names (matching `FeatureRegion::name` or `entity_ref`).
    #[serde(default)]
    pub targets: Vec<String>,
    /// Named SI parameter values (matching Puzzle's catalog keys, e.g. `x`, `y`, `z`, `p`, `h`,
    /// `T_inf`, `U`); units per key are in [`crate::capabilities()`].
    #[serde(default)]
    pub values: BTreeMap<String, f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendPreference {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SolverSettings {
    /// Target fine voxel spacing `h` [m]. If `None`, auto-selected from target voxel budget.
    pub voxel_size_m: Option<f32>,
    /// Target active voxel count [1] when `voxel_size_m` is `None` (default: 250_000 for inline speed).
    pub target_active_voxels: usize,
    /// Relative residual stopping criterion [1] for GMG-PCG (default: `1e-3` for ±20% inline speed).
    pub relative_tolerance: f64,
    /// Maximum PCG iterations.
    pub max_iterations: usize,
    /// Reuse previous solution on unchanged bricks when available.
    pub warm_start: bool,
    pub backend: BackendPreference,
}

impl Default for SolverSettings {
    fn default() -> Self {
        Self {
            voxel_size_m: None,
            target_active_voxels: 250_000,
            relative_tolerance: 1e-3,
            max_iterations: 200,
            warm_start: true,
            backend: BackendPreference::Auto,
        }
    }
}

/// Complete solver-neutral study definition shared across `blocks-engine`, `blocksd`, `blocks-mcp`,
/// and the `blocks-puzzle` study-bundle writer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudySpec {
    pub name: String,
    pub physics: Physics,
    pub solid_material: Option<Material>,
    pub fluid_material: Option<Material>,
    pub features: Vec<Feature>,
    pub settings: SolverSettings,
}

/// Upper bound on `SolverSettings::max_iterations` (a runaway value is a denial of service).
pub const MAX_SOLVER_ITERATIONS: usize = 100_000;

/// Largest number of natural frequencies a structural solve may request.
pub const MAX_MODAL_MODES: usize = 12;

/// Names of the six faces of the analysis box, in the order `-X, +X, -Y, +Y, -Z, +Z`.
pub const DOMAIN_FACE_NAMES: [&str; 6] = ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"];

/// What a feature's `targets` name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureTarget {
    /// One or more named geometry regions (`FeatureRegion::name` or `entity_ref`).
    Region,
    /// Exactly one face of the analysis box: `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`.
    DomainFace,
    /// The feature acts on the whole body / domain; targets are not used.
    None,
}

/// One entry of a feature's `values` map: its key, SI unit and whether it must be present.
pub(crate) struct ValueRule {
    pub key: &'static str,
    pub unit: &'static str,
    pub required: bool,
    pub description: &'static str,
}

const fn opt(key: &'static str, unit: &'static str, description: &'static str) -> ValueRule {
    ValueRule {
        key,
        unit,
        required: false,
        description,
    }
}

const fn req(key: &'static str, unit: &'static str, description: &'static str) -> ValueRule {
    ValueRule {
        key,
        unit,
        required: true,
        description,
    }
}

/// How a feature type consumes its `values` map for one physics. This table is the single
/// source for both [`Feature::validate`] and [`crate::capabilities()`]; they cannot drift.
pub(crate) struct FeatureRule {
    pub physics: Physics,
    pub feature_type: FeatureType,
    /// Every key the feature may carry. Anything else is rejected (a typo must not become 0).
    pub values: &'static [ValueRule],
    /// At least one key of this group must be present (empty = no such requirement).
    pub any_of: &'static [&'static str],
    pub target: FeatureTarget,
    pub notes: &'static str,
}

use crate::units as u;

const DISP_VALUES: &[ValueRule] = &[
    opt("x", u::METRE, "prescribed displacement along X"),
    opt("y", u::METRE, "prescribed displacement along Y"),
    opt("z", u::METRE, "prescribed displacement along Z"),
];
const FORCE_VALUES: &[ValueRule] = &[
    opt("x", u::NEWTON, "total force along X"),
    opt("y", u::NEWTON, "total force along Y"),
    opt("z", u::NEWTON, "total force along Z"),
];
const PRESSURE_VALUES: &[ValueRule] = &[req(
    "p",
    u::PASCAL,
    "pressure, positive pushing into the surface",
)];
const TRACTION_VALUES: &[ValueRule] = &[
    opt("tx", u::PASCAL, "surface traction along X"),
    opt("ty", u::PASCAL, "surface traction along Y"),
    opt("tz", u::PASCAL, "surface traction along Z"),
];
const GRAVITY_VALUES: &[ValueRule] = &[
    opt("gx", u::METRE_PER_SECOND_SQUARED, "acceleration along X"),
    opt("gy", u::METRE_PER_SECOND_SQUARED, "acceleration along Y"),
    opt("gz", u::METRE_PER_SECOND_SQUARED, "acceleration along Z"),
];
const TEMPERATURE_VALUES: &[ValueRule] = &[req("T", u::KELVIN, "absolute temperature (> 0)")];
const CONVECTION_VALUES: &[ValueRule] = &[
    req(
        "h",
        u::WATT_PER_SQUARE_METRE_KELVIN,
        "film coefficient (> 0)",
    ),
    req("T_inf", u::KELVIN, "absolute ambient temperature (> 0)"),
];
const HEAT_FLUX_VALUES: &[ValueRule] = &[req(
    "q",
    u::WATT_PER_SQUARE_METRE,
    "heat flux into the solid",
)];
const CHT_HEAT_FLUX_VALUES: &[ValueRule] = &[
    opt("q", u::WATT_PER_SQUARE_METRE, "heat flux into the solid"),
    opt(
        "Q",
        u::WATT,
        "total power into the solid (domain-face targets only)",
    ),
];
const HEAT_GENERATION_VALUES: &[ValueRule] = &[req(
    "q",
    u::WATT_PER_CUBIC_METRE,
    "volumetric heat generation in the solid",
)];
const INLET_VALUES: &[ValueRule] = &[
    opt(
        "U",
        u::METRE_PER_SECOND,
        "speed along the inward face normal",
    ),
    opt("x", u::METRE_PER_SECOND, "velocity component along X"),
    opt("y", u::METRE_PER_SECOND, "velocity component along Y"),
    opt("z", u::METRE_PER_SECOND, "velocity component along Z"),
];
const CHT_INLET_VALUES: &[ValueRule] = &[
    opt(
        "U",
        u::METRE_PER_SECOND,
        "speed along the inward face normal",
    ),
    opt("x", u::METRE_PER_SECOND, "velocity component along X"),
    opt("y", u::METRE_PER_SECOND, "velocity component along Y"),
    opt("z", u::METRE_PER_SECOND, "velocity component along Z"),
    req("T", u::KELVIN, "absolute inlet temperature (> 0)"),
];
const OUTLET_VALUES: &[ValueRule] = &[req("p", u::PASCAL, "gauge pressure at the outlet")];
const BODY_FORCE_VALUES: &[ValueRule] = &[
    opt(
        "fx",
        u::NEWTON_PER_CUBIC_METRE,
        "body force density along X",
    ),
    opt(
        "fy",
        u::NEWTON_PER_CUBIC_METRE,
        "body force density along Y",
    ),
    opt(
        "fz",
        u::NEWTON_PER_CUBIC_METRE,
        "body force density along Z",
    ),
];

const XYZ: &[&str] = &["x", "y", "z"];
const INLET_ANY: &[&str] = &["U", "x", "y", "z"];
const INLET_NOTES: &str = "Exactly one per study, on exactly one domain face. Give either 'U' or components; 'U' and 'x' together are rejected. The speed must be non-zero and the velocity must point into the domain through the face. Any of the six domain faces may be used.";
const OUTLET_NOTES: &str =
    "Exactly one per study, on exactly one domain face other than the inlet face.";
const BODY_FORCE_NOTES: &str = "At most one per study; acts on the whole fluid.";
const WALL_NOTES: &str =
    "Informational: solid surfaces and all other domain faces are no-slip walls by construction.";

const fn rule(
    physics: Physics,
    feature_type: FeatureType,
    values: &'static [ValueRule],
    any_of: &'static [&'static str],
    target: FeatureTarget,
    notes: &'static str,
) -> FeatureRule {
    FeatureRule {
        physics,
        feature_type,
        values,
        any_of,
        target,
        notes,
    }
}

/// Every (physics, feature type) pair Blocks solves. Anything not listed is rejected as
/// `unsupported_feature` (for example `symmetry` on a fluid domain face: the LBM kernels have
/// no free-slip closure, and it must not silently behave as a wall).
pub(crate) const FEATURE_RULES: &[FeatureRule] = {
    use FeatureTarget as T;
    use FeatureType as F;
    use Physics as P;
    &[
        rule(
            P::SolidMechanics,
            F::Fixed,
            &[],
            &[],
            T::Region,
            "All displacement components are zero on the region.",
        ),
        rule(
            P::SolidMechanics,
            F::Displacement,
            DISP_VALUES,
            XYZ,
            T::Region,
            "Only the components given are constrained.",
        ),
        rule(
            P::SolidMechanics,
            F::Force,
            FORCE_VALUES,
            XYZ,
            T::Region,
            "Total force, distributed by surface area; split equally between targets when several are named.",
        ),
        rule(
            P::SolidMechanics,
            F::Pressure,
            PRESSURE_VALUES,
            &[],
            T::Region,
            "Applied along the inward surface normal; the total force equals p times the region area.",
        ),
        rule(
            P::SolidMechanics,
            F::Traction,
            TRACTION_VALUES,
            &["tx", "ty", "tz"],
            T::Region,
            "Force per unit area in world axes.",
        ),
        rule(
            P::SolidMechanics,
            F::Gravity,
            GRAVITY_VALUES,
            &["gx", "gy", "gz"],
            T::None,
            "Body acceleration; components not given are zero (no -9.81 is assumed).",
        ),
        rule(
            P::HeatTransfer,
            F::Temperature,
            TEMPERATURE_VALUES,
            &[],
            T::Region,
            "The target '*' or 'all' selects every boundary voxel.",
        ),
        rule(
            P::HeatTransfer,
            F::Convection,
            CONVECTION_VALUES,
            &[],
            T::Region,
            "The target '*' or 'all' selects every boundary voxel.",
        ),
        rule(
            P::HeatTransfer,
            F::HeatFlux,
            HEAT_FLUX_VALUES,
            &[],
            T::Region,
            "The target '*' or 'all' selects every boundary voxel.",
        ),
        rule(
            P::HeatTransfer,
            F::HeatGeneration,
            HEAT_GENERATION_VALUES,
            &[],
            T::None,
            "Acts on the whole solid.",
        ),
        rule(
            P::HeatTransfer,
            F::Symmetry,
            &[],
            &[],
            T::None,
            "Adiabatic boundary; this is the natural condition, so the feature changes nothing.",
        ),
        rule(
            P::FluidFlow,
            F::VelocityInlet,
            INLET_VALUES,
            INLET_ANY,
            T::DomainFace,
            INLET_NOTES,
        ),
        rule(
            P::FluidFlow,
            F::PressureOutlet,
            OUTLET_VALUES,
            &[],
            T::DomainFace,
            OUTLET_NOTES,
        ),
        rule(
            P::FluidFlow,
            F::BodyForce,
            BODY_FORCE_VALUES,
            &["fx", "fy", "fz"],
            T::None,
            BODY_FORCE_NOTES,
        ),
        rule(P::FluidFlow, F::Wall, &[], &[], T::None, WALL_NOTES),
        rule(
            P::ConjugateHeatTransfer,
            F::VelocityInlet,
            CHT_INLET_VALUES,
            INLET_ANY,
            T::DomainFace,
            INLET_NOTES,
        ),
        rule(
            P::ConjugateHeatTransfer,
            F::PressureOutlet,
            OUTLET_VALUES,
            &[],
            T::DomainFace,
            OUTLET_NOTES,
        ),
        rule(
            P::ConjugateHeatTransfer,
            F::BodyForce,
            BODY_FORCE_VALUES,
            &["fx", "fy", "fz"],
            T::None,
            BODY_FORCE_NOTES,
        ),
        rule(
            P::ConjugateHeatTransfer,
            F::Wall,
            &[],
            &[],
            T::None,
            WALL_NOTES,
        ),
        rule(
            P::ConjugateHeatTransfer,
            F::Temperature,
            TEMPERATURE_VALUES,
            &[],
            T::Region,
            "A target is a geometry region, or a domain face name selecting the solid voxels on that face of the analysis box.",
        ),
        rule(
            P::ConjugateHeatTransfer,
            F::HeatFlux,
            CHT_HEAT_FLUX_VALUES,
            &["q", "Q"],
            T::Region,
            "Give either flux 'q' or total power 'Q', not both. A target is a geometry region or a domain face name; 'Q' needs domain-face targets.",
        ),
        rule(
            P::ConjugateHeatTransfer,
            F::HeatGeneration,
            HEAT_GENERATION_VALUES,
            &[],
            T::None,
            "Acts on the whole solid.",
        ),
    ]
};

/// The rule for `(physics, feature_type)`, or `None` when Blocks does not solve that pair.
pub(crate) fn feature_rule(
    physics: Physics,
    feature_type: FeatureType,
) -> Option<&'static FeatureRule> {
    FEATURE_RULES
        .iter()
        .find(|r| r.physics == physics && r.feature_type == feature_type)
}

/// One value of a feature as the solver read it: key, number and SI unit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterpretedValue {
    pub key: String,
    pub value: f64,
    /// SI unit of `value` (the same string `capabilities()` lists for this key).
    pub unit: String,
}

/// One resolved target of a feature.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterpretedTarget {
    /// The name as given in the study.
    pub name: String,
    /// What the name resolved to (`region` or `domain_face`).
    pub kind: FeatureTarget,
    /// Voxel region tag, when the target is a geometry region.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_id: Option<u16>,
    /// Surface area the target resolved to on the solved grid [m^2].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub area_m2: Option<f64>,
}

/// A boundary condition or load exactly as it was solved, for clients to show to the user.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterpretedFeature {
    pub id: String,
    #[serde(rename = "type")]
    pub feature_type: FeatureType,
    pub targets: Vec<InterpretedTarget>,
    pub values: Vec<InterpretedValue>,
    /// Total resolved area of all targets [m^2]; `None` for body loads without targets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_area_m2: Option<f64>,
}

impl Feature {
    fn rule(&self, physics: Physics) -> Result<&'static FeatureRule> {
        feature_rule(physics, self.feature_type).ok_or_else(|| BlocksError::UnsupportedFeature {
            physics: format!("{physics:?}"),
            feature: format!("{:?} (feature '{}')", self.feature_type, self.id),
        })
    }

    /// The feature's values with the SI unit each one is read in for `physics`
    /// (validates the feature first, so no unknown key can appear).
    pub fn values_with_units(&self, physics: Physics) -> Result<Vec<InterpretedValue>> {
        self.validate(physics)?;
        let rule = self.rule(physics)?;
        Ok(rule
            .values
            .iter()
            .filter_map(|v| {
                self.values.get(v.key).map(|&value| InterpretedValue {
                    key: v.key.to_string(),
                    value,
                    unit: v.unit.to_string(),
                })
            })
            .collect())
    }

    /// What this feature's targets name for `physics` (region, domain face or nothing).
    pub fn target_kind(&self, physics: Physics) -> Result<FeatureTarget> {
        Ok(self.rule(physics)?.target)
    }

    /// Strict per-feature validation for `physics`: the type must be supported, every key must be
    /// known, every value finite, required values present. Nothing is ever defaulted.
    pub fn validate(&self, physics: Physics) -> Result<()> {
        let rule = self.rule(physics)?;
        let ctx = format!("feature '{}' ({:?})", self.id, self.feature_type);
        let allowed: Vec<&str> = rule.values.iter().map(|v| v.key).collect();
        for (key, val) in &self.values {
            if !allowed.contains(&key.as_str()) {
                return Err(BlocksError::InvalidParameter(format!(
                    "{ctx}: unknown value key '{key}' (allowed: {allowed:?})"
                )));
            }
            if !val.is_finite() {
                return Err(BlocksError::InvalidParameter(format!(
                    "{ctx}: value '{key}' = {val} must be finite"
                )));
            }
        }
        for v in rule.values.iter().filter(|v| v.required) {
            if !self.values.contains_key(v.key) {
                return Err(BlocksError::InvalidParameter(format!(
                    "{ctx}: missing required value '{}' [{}]",
                    v.key, v.unit
                )));
            }
        }
        if !rule.any_of.is_empty() && !rule.any_of.iter().any(|k| self.values.contains_key(*k)) {
            return Err(BlocksError::InvalidParameter(format!(
                "{ctx}: needs at least one of {:?}; no value is assumed",
                rule.any_of
            )));
        }
        if rule.target != FeatureTarget::None && self.targets.is_empty() {
            return Err(BlocksError::InvalidParameter(format!(
                "{ctx}: no target region/face given"
            )));
        }
        if self.targets.iter().any(|t| t.trim().is_empty()) {
            return Err(BlocksError::InvalidParameter(format!(
                "{ctx}: empty target name"
            )));
        }
        match self.feature_type {
            FeatureType::Temperature => {
                let t = self.values["T"];
                if t <= 0.0 {
                    return Err(BlocksError::InvalidParameter(format!(
                        "{ctx}: absolute temperature T = {t} K must be > 0"
                    )));
                }
            }
            FeatureType::Convection => {
                let (h, t) = (self.values["h"], self.values["T_inf"]);
                if h <= 0.0 || t <= 0.0 {
                    return Err(BlocksError::InvalidParameter(format!(
                        "{ctx}: h = {h} W/m^2K and T_inf = {t} K must both be > 0"
                    )));
                }
            }
            FeatureType::HeatFlux => {
                if self.values.contains_key("q") && self.values.contains_key("Q") {
                    return Err(BlocksError::InvalidParameter(format!(
                        "{ctx}: give either flux 'q' [W/m^2] or total power 'Q' [W], not both"
                    )));
                }
            }
            FeatureType::VelocityInlet => {
                if self.values.contains_key("U") && self.values.contains_key("x") {
                    return Err(BlocksError::InvalidParameter(format!(
                        "{ctx}: 'U' and 'x' both set the face-normal inlet speed; give one"
                    )));
                }
                let speed2: f64 = ["U", "x", "y", "z"]
                    .iter()
                    .filter_map(|k| self.values.get(*k))
                    .map(|v| v * v)
                    .sum();
                if speed2 <= 0.0 {
                    return Err(BlocksError::InvalidParameter(format!(
                        "{ctx}: inlet velocity is zero; a velocity inlet needs a non-zero speed"
                    )));
                }
                if let Some(&t) = self.values.get("T")
                    && t <= 0.0
                {
                    return Err(BlocksError::InvalidParameter(format!(
                        "{ctx}: inlet temperature T = {t} K must be > 0"
                    )));
                }
                if self.targets.len() != 1 {
                    return Err(BlocksError::InvalidParameter(format!(
                        "{ctx}: a velocity inlet takes exactly one domain face, got {}",
                        self.targets.len()
                    )));
                }
            }
            FeatureType::PressureOutlet if self.targets.len() != 1 => {
                return Err(BlocksError::InvalidParameter(format!(
                    "{ctx}: a pressure outlet takes exactly one domain face, got {}",
                    self.targets.len()
                )));
            }
            _ => {}
        }
        Ok(())
    }
}

impl StudySpec {
    /// Strict validation: settings, material values (finite, positive, required per physics) and
    /// every feature (supported type, known keys, required values, finite numbers). A study that
    /// would previously have run with silently defaulted values is rejected here.
    pub fn validate(&self) -> Result<()> {
        self.validate_settings_and_materials()?;
        let mut ids = std::collections::BTreeSet::new();
        for f in &self.features {
            f.validate(self.physics)?;
            if !f.id.is_empty() && !ids.insert(f.id.as_str()) {
                return Err(BlocksError::InvalidParameter(format!(
                    "duplicate feature id '{}'",
                    f.id
                )));
            }
        }
        if matches!(
            self.physics,
            Physics::FluidFlow | Physics::ConjugateHeatTransfer
        ) {
            let count =
                |t: FeatureType| self.features.iter().filter(|f| f.feature_type == t).count();
            let (n_in, n_out) = (
                count(FeatureType::VelocityInlet),
                count(FeatureType::PressureOutlet),
            );
            if n_in > 1 || n_out > 1 {
                return Err(BlocksError::InvalidParameter(format!(
                    "{n_in} velocity inlets and {n_out} pressure outlets given; exactly one of each is supported (duplicates are not merged)"
                )));
            }
            if n_in != 1 || n_out != 1 {
                return Err(BlocksError::IllPosed(format!(
                    "a fluid/CHT study needs exactly one velocity_inlet and one pressure_outlet (got {n_in} and {n_out})"
                )));
            }
        }
        Ok(())
    }

    fn validate_settings_and_materials(&self) -> Result<()> {
        if self.settings.max_iterations == 0 || self.settings.max_iterations > MAX_SOLVER_ITERATIONS
        {
            return Err(BlocksError::InvalidParameter(format!(
                "max_iterations = {} must lie in 1..={MAX_SOLVER_ITERATIONS}",
                self.settings.max_iterations
            )));
        }
        if self.settings.target_active_voxels == 0 {
            return Err(BlocksError::InvalidParameter(
                "target_active_voxels must be >= 1".into(),
            ));
        }
        if self.settings.relative_tolerance >= 1.0 {
            return Err(BlocksError::InvalidParameter(
                "relative_tolerance must be < 1".into(),
            ));
        }
        for m in [&self.solid_material, &self.fluid_material]
            .into_iter()
            .flatten()
        {
            m.validate()?;
        }
        let need = |m: &Option<Material>,
                    role: &str,
                    field: &str,
                    v: fn(&Material) -> Option<f64>| {
            match m {
                Some(mat) if v(mat).is_none() => Err(BlocksError::InvalidParameter(format!(
                    "{role} '{}' is missing {field}, which {:?} requires",
                    mat.name, self.physics
                ))),
                _ => Ok(()),
            }
        };
        match self.physics {
            Physics::SolidMechanics => {
                need(
                    &self.solid_material,
                    "solid_material",
                    "youngs_modulus_pa",
                    |m| m.youngs_modulus_pa,
                )?;
                need(
                    &self.solid_material,
                    "solid_material",
                    "poissons_ratio",
                    |m| m.poissons_ratio,
                )?;
            }
            Physics::HeatTransfer => {
                need(
                    &self.solid_material,
                    "solid_material",
                    "thermal_conductivity_w_mk",
                    |m| m.thermal_conductivity_w_mk,
                )?;
            }
            Physics::FluidFlow => {
                need(
                    &self.fluid_material,
                    "fluid_material",
                    "dynamic_viscosity_pa_s",
                    |m| m.dynamic_viscosity_pa_s,
                )?;
            }
            Physics::ConjugateHeatTransfer => {
                need(
                    &self.solid_material,
                    "solid_material",
                    "thermal_conductivity_w_mk",
                    |m| m.thermal_conductivity_w_mk,
                )?;
                need(
                    &self.fluid_material,
                    "fluid_material",
                    "thermal_conductivity_w_mk",
                    |m| m.thermal_conductivity_w_mk,
                )?;
                need(
                    &self.fluid_material,
                    "fluid_material",
                    "specific_heat_j_kgk",
                    |m| m.specific_heat_j_kgk,
                )?;
                need(
                    &self.fluid_material,
                    "fluid_material",
                    "dynamic_viscosity_pa_s",
                    |m| m.dynamic_viscosity_pa_s,
                )?;
            }
        }
        self.validate_legacy()
    }

    fn validate_legacy(&self) -> Result<()> {
        if let Some(h) = self.settings.voxel_size_m
            && (!h.is_finite() || h <= 0.0)
        {
            return Err(BlocksError::InvalidParameter(
                "voxel_size_m must be finite and positive".into(),
            ));
        }
        if self.settings.relative_tolerance <= 0.0 || !self.settings.relative_tolerance.is_finite()
        {
            return Err(BlocksError::InvalidParameter(
                "relative_tolerance must be finite and positive".into(),
            ));
        }
        match self.physics {
            Physics::SolidMechanics | Physics::HeatTransfer => {
                if self.solid_material.is_none() {
                    return Err(BlocksError::InvalidParameter(
                        "solid_material is required for structural/thermal studies".into(),
                    ));
                }
            }
            Physics::FluidFlow => {
                if self.fluid_material.is_none() {
                    return Err(BlocksError::InvalidParameter(
                        "fluid_material is required for fluid studies".into(),
                    ));
                }
            }
            Physics::ConjugateHeatTransfer => {
                if self.solid_material.is_none() || self.fluid_material.is_none() {
                    return Err(BlocksError::InvalidParameter(
                        "both solid_material and fluid_material are required for CHT".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feat(t: FeatureType, targets: &[&str], vals: &[(&str, f64)]) -> Feature {
        Feature {
            id: format!("{t:?}"),
            feature_type: t,
            targets: targets.iter().map(|s| s.to_string()).collect(),
            values: vals.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        }
    }

    fn solid(features: Vec<Feature>) -> StudySpec {
        StudySpec {
            name: "s".into(),
            physics: Physics::SolidMechanics,
            solid_material: Some(Material::structural_steel()),
            fluid_material: None,
            features,
            settings: SolverSettings::default(),
        }
    }

    fn fluid(features: Vec<Feature>) -> StudySpec {
        StudySpec {
            name: "f".into(),
            physics: Physics::FluidFlow,
            solid_material: None,
            fluid_material: Some(Material::air_20c()),
            features,
            settings: SolverSettings::default(),
        }
    }

    fn msg(r: Result<()>) -> String {
        r.unwrap_err().to_string()
    }

    #[test]
    fn well_formed_studies_pass() {
        solid(vec![
            feat(FeatureType::Fixed, &["root"], &[]),
            feat(FeatureType::Force, &["tip"], &[("y", -500.0)]),
            feat(FeatureType::Gravity, &[], &[("gz", -9.81)]),
        ])
        .validate()
        .unwrap();
        fluid(vec![
            feat(FeatureType::VelocityInlet, &["x_min"], &[("U", 1.0)]),
            feat(FeatureType::PressureOutlet, &["x_max"], &[("p", 0.0)]),
        ])
        .validate()
        .unwrap();
    }

    #[test]
    fn valueless_loads_are_errors_not_zero() {
        for (t, keys) in [
            (FeatureType::Force, "x"),
            (FeatureType::Pressure, "p"),
            (FeatureType::Traction, "tx"),
            (FeatureType::Gravity, "gx"),
            (FeatureType::Displacement, "x"),
        ] {
            let m = msg(solid(vec![feat(t, &["face"], &[])]).validate());
            assert!(m.contains(keys), "{t:?}: {m}");
        }
        let mut heat = solid(vec![feat(FeatureType::HeatFlux, &["face"], &[])]);
        heat.physics = Physics::HeatTransfer;
        assert!(msg(heat.validate()).contains("'q'"));
    }

    #[test]
    fn unknown_keys_and_non_finite_values_are_rejected() {
        // A Sprint-style typo: `fy` on a force would previously have meant "zero force".
        let m = msg(solid(vec![feat(FeatureType::Force, &["tip"], &[("fy", -500.0)])]).validate());
        assert!(m.contains("unknown value key 'fy'"), "{m}");
        let m = msg(solid(vec![feat(FeatureType::Force, &["tip"], &[("y", f64::NAN)])]).validate());
        assert!(m.contains("finite"), "{m}");
        let m = msg(solid(vec![feat(FeatureType::Force, &[], &[("y", 1.0)])]).validate());
        assert!(m.contains("no target"), "{m}");
    }

    #[test]
    fn inlet_has_no_default_speed_and_duplicates_are_errors() {
        let m = msg(fluid(vec![
            feat(FeatureType::VelocityInlet, &["x_min"], &[]),
            feat(FeatureType::PressureOutlet, &["x_max"], &[("p", 0.0)]),
        ])
        .validate());
        assert!(m.contains("at least one of"), "{m}");

        let mut dup = fluid(vec![
            feat(FeatureType::VelocityInlet, &["x_min"], &[("U", 1.0)]),
            feat(FeatureType::VelocityInlet, &["y_min"], &[("U", 1.0)]),
            feat(FeatureType::PressureOutlet, &["x_max"], &[("p", 0.0)]),
        ]);
        dup.features[1].id = "second_inlet".into();
        assert!(msg(dup.validate()).contains("exactly one of each"));

        let e = fluid(vec![feat(
            FeatureType::VelocityInlet,
            &["x_min"],
            &[("U", 1.0)],
        )])
        .validate()
        .unwrap_err();
        assert_eq!(e.code(), "ill_posed");
    }

    #[test]
    fn fluid_symmetry_is_refused_as_unsupported() {
        let e = fluid(vec![
            feat(FeatureType::VelocityInlet, &["x_min"], &[("U", 1.0)]),
            feat(FeatureType::PressureOutlet, &["x_max"], &[("p", 0.0)]),
            feat(FeatureType::Symmetry, &["y_min"], &[]),
        ])
        .validate()
        .unwrap_err();
        assert_eq!(e.code(), "unsupported_feature");
    }

    #[test]
    fn material_values_and_iteration_counts_are_checked() {
        let mut s = solid(vec![feat(FeatureType::Fixed, &["root"], &[])]);
        s.solid_material.as_mut().unwrap().youngs_modulus_pa = Some(-1.0);
        assert!(msg(s.validate()).contains("youngs_modulus_pa"));

        let mut s = solid(vec![feat(FeatureType::Fixed, &["root"], &[])]);
        s.solid_material.as_mut().unwrap().density_kg_m3 = f64::NAN;
        assert!(msg(s.validate()).contains("density_kg_m3"));

        let mut s = solid(vec![feat(FeatureType::Fixed, &["root"], &[])]);
        s.solid_material.as_mut().unwrap().poissons_ratio = Some(0.5);
        assert!(msg(s.validate()).contains("poissons_ratio"));

        let mut s = solid(vec![feat(FeatureType::Fixed, &["root"], &[])]);
        s.solid_material.as_mut().unwrap().youngs_modulus_pa = None;
        assert!(msg(s.validate()).contains("missing youngs_modulus_pa"));

        let mut s = solid(vec![feat(FeatureType::Fixed, &["root"], &[])]);
        s.settings.max_iterations = 0;
        assert!(msg(s.validate()).contains("max_iterations"));
        s.settings.max_iterations = usize::MAX;
        assert!(msg(s.validate()).contains("max_iterations"));
    }
}
