use serde::{Deserialize, Serialize};

use crate::error::{BlocksError, Result};

/// Material properties in strict SI units (matching Puzzle's registry).
///
/// The unit of every property is part of its field name and is listed by
/// [`MATERIAL_PROPERTY_UNITS`] (exposed through `capabilities()`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
    /// Display name. For a library material this is the library display name; the stable
    /// identifier is the library id (see [`material_library`]).
    pub name: String,
    /// Young's modulus E [Pa] (solids).
    pub youngs_modulus_pa: Option<f64>,
    /// Poisson's ratio nu [dimensionless] (solids).
    pub poissons_ratio: Option<f64>,
    /// Mass density rho [kg/m^3].
    pub density_kg_m3: f64,
    /// Tensile yield strength [Pa] (for ConfidenceReport near-yield / yield flags).
    pub yield_strength_pa: Option<f64>,
    /// Thermal conductivity k [W/(m*K)].
    pub thermal_conductivity_w_mk: Option<f64>,
    /// Specific heat capacity cp [J/(kg*K)].
    pub specific_heat_j_kgk: Option<f64>,
    /// Coefficient of thermal expansion alpha [1/K].
    pub thermal_expansion_1_k: Option<f64>,
    /// Dynamic viscosity mu [Pa*s] (fluids).
    pub dynamic_viscosity_pa_s: Option<f64>,
}

impl Material {
    /// Structural steel (ASTM A36 / EN S235 generic).
    pub fn structural_steel() -> Self {
        Self {
            name: "Structural steel".into(),
            youngs_modulus_pa: Some(200e9),
            poissons_ratio: Some(0.30),
            density_kg_m3: 7850.0,
            yield_strength_pa: Some(250e6),
            thermal_conductivity_w_mk: Some(50.0),
            specific_heat_j_kgk: Some(460.0),
            thermal_expansion_1_k: Some(12.0e-6),
            dynamic_viscosity_pa_s: None,
        }
    }

    /// 6061-T6 Aluminum (matches Sprint's default bracket material).
    pub fn aluminum_6061_t6() -> Self {
        Self {
            name: "6061-T6 Aluminum".into(),
            youngs_modulus_pa: Some(68.9e9),
            poissons_ratio: Some(0.33),
            density_kg_m3: 2700.0,
            yield_strength_pa: Some(276e6),
            thermal_conductivity_w_mk: Some(167.0),
            specific_heat_j_kgk: Some(896.0),
            thermal_expansion_1_k: Some(23.6e-6),
            dynamic_viscosity_pa_s: None,
        }
    }

    /// Ti-6Al-4V Titanium.
    pub fn titanium_ti6al4v() -> Self {
        Self {
            name: "Titanium Ti-6Al-4V".into(),
            youngs_modulus_pa: Some(114e9),
            poissons_ratio: Some(0.34),
            density_kg_m3: 4430.0,
            yield_strength_pa: Some(880e6),
            thermal_conductivity_w_mk: Some(6.7),
            specific_heat_j_kgk: Some(526.0),
            thermal_expansion_1_k: Some(8.6e-6),
            dynamic_viscosity_pa_s: None,
        }
    }

    /// Copper (pure / heatsink).
    pub fn copper() -> Self {
        Self {
            name: "Copper".into(),
            youngs_modulus_pa: Some(117e9),
            poissons_ratio: Some(0.34),
            density_kg_m3: 8960.0,
            yield_strength_pa: Some(70e6),
            thermal_conductivity_w_mk: Some(398.0),
            specific_heat_j_kgk: Some(385.0),
            thermal_expansion_1_k: Some(16.5e-6),
            dynamic_viscosity_pa_s: None,
        }
    }

    /// Dry air at 20 degC, 1 atm.
    pub fn air_20c() -> Self {
        Self {
            name: "Air (20 C)".into(),
            youngs_modulus_pa: None,
            poissons_ratio: None,
            density_kg_m3: 1.204,
            yield_strength_pa: None,
            thermal_conductivity_w_mk: Some(0.0257),
            specific_heat_j_kgk: Some(1006.0),
            thermal_expansion_1_k: None,
            dynamic_viscosity_pa_s: Some(1.825e-5),
        }
    }

    /// Liquid water at 20 degC.
    pub fn water_20c() -> Self {
        Self {
            name: "Water (20 C)".into(),
            youngs_modulus_pa: None,
            poissons_ratio: None,
            density_kg_m3: 998.2,
            yield_strength_pa: None,
            thermal_conductivity_w_mk: Some(0.598),
            specific_heat_j_kgk: Some(4182.0),
            thermal_expansion_1_k: None,
            dynamic_viscosity_pa_s: Some(1.002e-3),
        }
    }

    /// Reject non-physical property values. Every supplied property must be finite; density,
    /// moduli, conductivity, heat capacity, yield strength and viscosity must be strictly
    /// positive; Poisson's ratio must lie in the linear-elastic range `[0, 0.495)`.
    pub fn validate(&self) -> Result<()> {
        let bad = |field: &str, v: f64, why: &str| {
            Err(BlocksError::InvalidParameter(format!(
                "material '{}': {field} = {v} {why}",
                self.name
            )))
        };
        if !(self.density_kg_m3.is_finite() && self.density_kg_m3 > 0.0) {
            return bad(
                "density_kg_m3",
                self.density_kg_m3,
                "must be finite and > 0",
            );
        }
        let positive: [(&str, Option<f64>); 5] = [
            ("youngs_modulus_pa", self.youngs_modulus_pa),
            ("yield_strength_pa", self.yield_strength_pa),
            ("thermal_conductivity_w_mk", self.thermal_conductivity_w_mk),
            ("specific_heat_j_kgk", self.specific_heat_j_kgk),
            ("dynamic_viscosity_pa_s", self.dynamic_viscosity_pa_s),
        ];
        for (field, val) in positive {
            if let Some(v) = val
                && !(v.is_finite() && v > 0.0)
            {
                return bad(field, v, "must be finite and > 0");
            }
        }
        if let Some(nu) = self.poissons_ratio
            && !(nu.is_finite() && (0.0..0.495).contains(&nu))
        {
            return bad("poissons_ratio", nu, "must lie in [0, 0.495)");
        }
        if let Some(a) = self.thermal_expansion_1_k
            && !a.is_finite()
        {
            return bad("thermal_expansion_1_k", a, "must be finite");
        }
        Ok(())
    }

    /// Kinematic viscosity nu = mu / rho [m^2/s] for LBM fluid solves.
    pub fn kinematic_viscosity_m2_s(&self) -> Option<f64> {
        self.dynamic_viscosity_pa_s
            .map(|mu| mu / self.density_kg_m3)
    }

    /// Convert Sprint's mm/MPa/kg-m3 material descriptor into SI `Material`.
    pub fn from_sprint_mpa(
        name: impl Into<String>,
        e_mpa: f64,
        nu: f64,
        rho_kg_m3: f64,
        yield_mpa: Option<f64>,
    ) -> Self {
        Self {
            name: name.into(),
            youngs_modulus_pa: Some(e_mpa * 1e6),
            poissons_ratio: Some(nu),
            density_kg_m3: rho_kg_m3,
            yield_strength_pa: yield_mpa.map(|y| y * 1e6),
            thermal_conductivity_w_mk: None,
            specific_heat_j_kgk: None,
            thermal_expansion_1_k: None,
            dynamic_viscosity_pa_s: None,
        }
    }
}

/// `(property field name, SI unit)` for every numeric field of [`Material`].
pub const MATERIAL_PROPERTY_UNITS: [(&str, &str); 8] = [
    ("youngs_modulus_pa", crate::units::PASCAL),
    ("poissons_ratio", crate::units::DIMENSIONLESS),
    ("density_kg_m3", crate::units::KILOGRAM_PER_CUBIC_METRE),
    ("yield_strength_pa", crate::units::PASCAL),
    (
        "thermal_conductivity_w_mk",
        crate::units::WATT_PER_METRE_KELVIN,
    ),
    (
        "specific_heat_j_kgk",
        crate::units::JOULE_PER_KILOGRAM_KELVIN,
    ),
    ("thermal_expansion_1_k", crate::units::PER_KELVIN),
    ("dynamic_viscosity_pa_s", crate::units::PASCAL_SECOND),
];

/// Whether a library material is a solid or a fluid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialKind {
    Solid,
    Fluid,
}

/// One entry of the built-in material library.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialEntry {
    /// Stable identifier (never changes once published; safe to store in files).
    pub id: String,
    /// Display name (equal to `properties.name`).
    pub name: String,
    pub kind: MaterialKind,
    /// The full property set in SI units.
    pub properties: Material,
}

/// The single built-in material table: `(stable id, kind, constructor)`.
const LIBRARY: [(&str, MaterialKind, fn() -> Material); 6] = [
    (
        "structural_steel",
        MaterialKind::Solid,
        Material::structural_steel,
    ),
    (
        "aluminum_6061_t6",
        MaterialKind::Solid,
        Material::aluminum_6061_t6,
    ),
    (
        "titanium_ti6al4v",
        MaterialKind::Solid,
        Material::titanium_ti6al4v,
    ),
    ("copper", MaterialKind::Solid, Material::copper),
    ("air_20c", MaterialKind::Fluid, Material::air_20c),
    ("water_20c", MaterialKind::Fluid, Material::water_20c),
];

/// The built-in material library, in a stable order.
pub fn material_library() -> Vec<MaterialEntry> {
    LIBRARY
        .iter()
        .map(|&(id, kind, make)| {
            let properties = make();
            MaterialEntry {
                id: id.to_string(),
                name: properties.name.clone(),
                kind,
                properties,
            }
        })
        .collect()
}

fn normalized_name(name: &str) -> String {
    name.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn known_ids() -> String {
    LIBRARY
        .iter()
        .map(|(id, _, _)| *id)
        .collect::<Vec<_>>()
        .join(", ")
}

impl Material {
    /// Library material with exactly this stable id. An unknown id is an error; nothing is
    /// substituted.
    pub fn from_library_id(id: &str) -> Result<Self> {
        LIBRARY
            .iter()
            .find(|(lib_id, _, _)| *lib_id == id)
            .map(|(_, _, make)| make())
            .ok_or_else(|| {
                BlocksError::InvalidParameter(format!(
                    "unknown material id '{id}' (known ids: {})",
                    known_ids()
                ))
            })
    }

    /// Resolve a library material by stable id or, failing that, by display name (compared
    /// case-insensitively with whitespace collapsed). A name matching no entry, or more than
    /// one entry, is an error: a material is never guessed or substituted.
    pub fn resolve(id_or_name: &str) -> Result<Self> {
        if let Some((_, _, make)) = LIBRARY.iter().find(|(id, _, _)| *id == id_or_name) {
            return Ok(make());
        }
        let wanted = normalized_name(id_or_name);
        let matches: Vec<(&str, Material)> = LIBRARY
            .iter()
            .map(|(id, _, make)| (*id, make()))
            .filter(|(_, m)| normalized_name(&m.name) == wanted)
            .collect();
        match matches.as_slice() {
            [(_, material)] => Ok(material.clone()),
            [] => Err(BlocksError::InvalidParameter(format!(
                "unknown material '{id_or_name}': it is neither a material id nor a display name (known ids: {})",
                known_ids()
            ))),
            many => Err(BlocksError::InvalidParameter(format!(
                "ambiguous material name '{id_or_name}': it matches ids {}; use the id",
                many.iter()
                    .map(|(id, _)| *id)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }

    /// The library id of this material, when its name and every property equal a library entry
    /// exactly (an edited copy of a library material has no id).
    pub fn library_id(&self) -> Option<&'static str> {
        LIBRARY
            .iter()
            .find(|(_, _, make)| make() == *self)
            .map(|(id, _, _)| *id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_ids_and_names_are_unique_valid_and_round_trip() {
        let lib = material_library();
        assert_eq!(lib.len(), LIBRARY.len());
        let mut ids: Vec<&str> = lib.iter().map(|e| e.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), lib.len(), "ids must be unique");
        let mut names: Vec<String> = lib.iter().map(|e| normalized_name(&e.name)).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), lib.len(), "display names must be unique");
        for e in &lib {
            e.properties.validate().unwrap();
            assert_eq!(e.name, e.properties.name);
            assert_eq!(Material::from_library_id(&e.id).unwrap(), e.properties);
            assert_eq!(Material::resolve(&e.id).unwrap(), e.properties);
            assert_eq!(Material::resolve(&e.name).unwrap(), e.properties);
            assert_eq!(
                Material::resolve(&format!("  {}  ", e.name.to_uppercase())).unwrap(),
                e.properties
            );
            assert_eq!(e.properties.library_id(), Some(e.id.as_str()));
            match e.kind {
                MaterialKind::Solid => assert!(e.properties.youngs_modulus_pa.is_some()),
                MaterialKind::Fluid => assert!(e.properties.dynamic_viscosity_pa_s.is_some()),
            }
        }
        // Ids are a published contract.
        assert_eq!(
            lib.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(),
            [
                "structural_steel",
                "aluminum_6061_t6",
                "titanium_ti6al4v",
                "copper",
                "air_20c",
                "water_20c"
            ]
        );
    }

    #[test]
    fn unknown_or_partial_names_are_errors_never_a_substitute() {
        for bad in [
            "",
            "steel",
            "Aluminum",
            "6061",
            "unobtainium",
            "Structural_Steel",
        ] {
            let e = Material::resolve(bad).unwrap_err();
            assert_eq!(e.code(), "invalid_parameter", "{bad}");
            assert!(e.to_string().contains("structural_steel"), "{e}");
        }
        assert!(Material::from_library_id("Structural steel").is_err());
        let mut edited = Material::structural_steel();
        edited.youngs_modulus_pa = Some(210e9);
        assert_eq!(edited.library_id(), None);
    }

    #[test]
    fn every_numeric_material_field_has_a_unit() {
        let v = serde_json::to_value(Material {
            name: "all".into(),
            youngs_modulus_pa: Some(1.0),
            poissons_ratio: Some(0.1),
            density_kg_m3: 1.0,
            yield_strength_pa: Some(1.0),
            thermal_conductivity_w_mk: Some(1.0),
            specific_heat_j_kgk: Some(1.0),
            thermal_expansion_1_k: Some(1.0),
            dynamic_viscosity_pa_s: Some(1.0),
        })
        .unwrap();
        let mut numeric: Vec<&str> = v
            .as_object()
            .unwrap()
            .iter()
            .filter(|(_, val)| val.is_number())
            .map(|(k, _)| k.as_str())
            .collect();
        numeric.sort_unstable();
        let mut listed: Vec<&str> = MATERIAL_PROPERTY_UNITS.iter().map(|(k, _)| *k).collect();
        listed.sort_unstable();
        assert_eq!(numeric, listed);
    }
}
