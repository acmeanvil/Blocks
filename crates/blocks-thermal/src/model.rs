//! Thermal problem definition & Puzzle/Sprint IR adapter.

use std::collections::HashMap;

use blocks_core::{BlocksError, Feature, FeatureType, Material, Result};
use blocks_grid::BrickGrid;

/// Resolved thermal boundary condition attached to a voxel `region_id` (`0` = all untagged boundary,
/// `None` = entire boundary / whole body).
#[derive(Clone, Debug)]
pub enum ThermalBc {
    /// Prescribed temperature `T` [K] on named region (`region_id = None` applies to all cut cells).
    Temperature { region_id: Option<u16>, temp_k: f64 },
    /// Convective Robin BC: heat flux `q = h * (T_inf - T)` on exact SDF cut surface area `A_e`.
    Convection {
        region_id: Option<u16>,
        h_w_m2k: f64,
        t_inf_k: f64,
    },
    /// Prescribed inward heat flux `q` [W/m²] on exact SDF cut surface area `A_e`.
    HeatFlux { region_id: Option<u16>, q_w_m2: f64 },
    /// Volumetric internal heat generation `q_vol` [W/m³] over active solid volume `v_e * h^3`.
    HeatGeneration { q_w_m3: f64 },
}

/// Complete steady-state or implicit Backward-Euler transient thermal problem.
#[derive(Clone, Debug)]
pub struct ThermalProblem {
    /// Solid thermal conductivity `k` [W/(m*K)].
    pub conductivity_w_mk: f64,
    /// Solid volumetric heat capacity `rho * c_p` [J/(m^3*K)] (needed only for transient steps).
    pub rho_cp_j_m3k: f64,
    /// Boundary conditions & volumetric heat sources.
    pub bcs: Vec<ThermalBc>,
    /// Relative residual stopping criterion (default `1e-4` for <1% thermal accuracy).
    pub relative_tolerance: f64,
    /// Maximum PCG iterations.
    pub max_iterations: usize,
    /// Optional implicit Backward-Euler time step `dt` [s] + previous temperature field `T^n`.
    pub transient_dt_s: Option<f64>,
}

impl ThermalProblem {
    pub fn steady(material: &Material, bcs: Vec<ThermalBc>) -> Result<Self> {
        let k = material.thermal_conductivity_w_mk.ok_or_else(|| {
            BlocksError::InvalidParameter(format!(
                "material '{}' missing thermal_conductivity_w_mk",
                material.name
            ))
        })?;
        let rho_cp = material.density_kg_m3 * material.specific_heat_j_kgk.unwrap_or(500.0);
        Ok(Self {
            conductivity_w_mk: k,
            rho_cp_j_m3k: rho_cp,
            bcs,
            relative_tolerance: 1e-4,
            max_iterations: 40,
            transient_dt_s: None,
        })
    }

    /// Translate Puzzle/Sprint `Feature` list into `ThermalBc`s by matching `region.name` or `entity_ref`.
    pub fn from_features(
        grid: &BrickGrid,
        material: &Material,
        features: &[Feature],
    ) -> Result<Self> {
        let mut name_to_id: HashMap<&str, u16> = HashMap::new();
        for r in &grid.regions {
            name_to_id.insert(r.name.as_str(), r.id);
            if let Some(eref) = &r.entity_ref {
                name_to_id.insert(eref.as_str(), r.id);
            }
        }

        let mut bcs = Vec::new();
        for feat in features {
            match feat.feature_type {
                FeatureType::Temperature => {
                    let temp_k = *feat.values.get("T").ok_or_else(|| {
                        BlocksError::InvalidParameter("temperature feature missing 'T'".into())
                    })?;
                    for t in &feat.targets {
                        let rid = resolve_target(&name_to_id, t)?;
                        bcs.push(ThermalBc::Temperature {
                            region_id: rid,
                            temp_k,
                        });
                    }
                }
                FeatureType::Convection => {
                    let h = *feat.values.get("h").ok_or_else(|| {
                        BlocksError::InvalidParameter("convection feature missing 'h'".into())
                    })?;
                    let t_inf = *feat.values.get("T_inf").ok_or_else(|| {
                        BlocksError::InvalidParameter("convection feature missing 'T_inf'".into())
                    })?;
                    for t in &feat.targets {
                        let rid = resolve_target(&name_to_id, t)?;
                        bcs.push(ThermalBc::Convection {
                            region_id: rid,
                            h_w_m2k: h,
                            t_inf_k: t_inf,
                        });
                    }
                }
                FeatureType::HeatFlux => {
                    let q = *feat.values.get("q").ok_or_else(|| {
                        BlocksError::InvalidParameter("heat_flux feature missing 'q'".into())
                    })?;
                    for t in &feat.targets {
                        let rid = resolve_target(&name_to_id, t)?;
                        bcs.push(ThermalBc::HeatFlux {
                            region_id: rid,
                            q_w_m2: q,
                        });
                    }
                }
                FeatureType::HeatGeneration => {
                    let q = *feat.values.get("q").ok_or_else(|| {
                        BlocksError::InvalidParameter("heat_generation feature missing 'q'".into())
                    })?;
                    bcs.push(ThermalBc::HeatGeneration { q_w_m3: q });
                }
                FeatureType::Symmetry => {
                    // Natural adiabatic zero-flux boundary: no operator contribution required.
                }
                other => {
                    return Err(BlocksError::UnsupportedFeature {
                        physics: "heat_transfer".into(),
                        feature: format!("{other:?}"),
                    });
                }
            }
        }
        Self::steady(material, bcs)
    }
}

fn resolve_target(map: &HashMap<&str, u16>, target: &str) -> Result<Option<u16>> {
    if target == "*" || target == "all" {
        return Ok(None);
    }
    map.get(target).copied().map(Some).ok_or_else(|| {
        BlocksError::InvalidParameter(format!("unknown target region '{target}'"))
    })
}
