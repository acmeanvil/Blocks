use serde::{Deserialize, Serialize};

/// Material properties in strict SI units (matching Puzzle's registry).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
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
