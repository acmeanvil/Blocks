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

impl FeatureType {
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
/// All scalar values are stored in canonical SI units (`m`, `N`, `Pa`, `K`, `W`, `m/s`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Feature {
    pub id: String,
    #[serde(rename = "type")]
    pub feature_type: FeatureType,
    /// Target region names (matching `FeatureRegion::name` or `entity_ref`).
    #[serde(default)]
    pub targets: Vec<String>,
    /// Named SI parameter values (matching Puzzle's catalog keys, e.g. `x`, `y`, `z`, `p`, `h`, `T_inf`, `U`).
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
    /// Target fine voxel spacing `h` in metres. If `None`, auto-selected from target voxel budget.
    pub voxel_size_m: Option<f32>,
    /// Target active voxel count when `voxel_size_m` is `None` (default: 250_000 for inline speed).
    pub target_active_voxels: usize,
    /// Relative residual stopping criterion for GMG-PCG (default: `1e-3` for ±20% inline speed).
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
            max_iterations: 40,
            warm_start: true,
            backend: BackendPreference::Auto,
        }
    }
}

/// Complete solver-neutral study definition shared across `blocks-engine`, `blocksd`, `blocks-mcp`,
/// and `blocks-puzzle` ADR 0101 handoffs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudySpec {
    pub name: String,
    pub physics: Physics,
    pub solid_material: Option<Material>,
    pub fluid_material: Option<Material>,
    pub features: Vec<Feature>,
    pub settings: SolverSettings,
}

impl StudySpec {
    pub fn validate(&self) -> Result<()> {
        if let Some(h) = self.settings.voxel_size_m
            && (!h.is_finite() || h <= 0.0)
        {
            return Err(BlocksError::InvalidParameter(
                "voxel_size_m must be finite and positive".into(),
            ));
        }
        if self.settings.relative_tolerance <= 0.0 || !self.settings.relative_tolerance.is_finite() {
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
