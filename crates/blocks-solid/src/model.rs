//! Structural problem definition & Puzzle/Sprint IR adapter.

use std::collections::HashMap;

use blocks_core::{BlocksError, Feature, FeatureType, Material, Result};
use blocks_grid::BrickGrid;

/// Resolved structural boundary condition or body load in canonical SI units.
#[derive(Clone, Debug)]
pub enum StructuralBc {
    /// Fixed displacement (`u = 0`) on named region.
    Fixed { region_id: u16 },
    /// Prescribed displacement components (`Some(val)` constrains that axis in metres, `None` leaves free).
    Displacement {
        region_id: u16,
        ux: Option<f64>,
        uy: Option<f64>,
        uz: Option<f64>,
    },
    /// Symmetry plane on region: constrains displacement normal to the region's average face normal.
    Symmetry { region_id: u16, normal_axis: usize },
    /// Total force `[Fx, Fy, Fz]` [N] distributed proportionally to exact cut surface area over `region_id`.
    Force { region_id: u16, force_n: [f64; 3] },
    /// Uniform pressure `p` [Pa] pushing inward (`-p * n_outward`) over `region_id`.
    Pressure { region_id: u16, pressure_pa: f64 },
    /// Uniform surface traction `[tx, ty, tz]` [Pa] over `region_id`.
    Traction {
        region_id: u16,
        traction_pa: [f64; 3],
    },
    /// Uniform body gravity `[gx, gy, gz]` [m/s^2] scaled by material density and exact cell volume.
    Gravity { accel_m_s2: [f64; 3] },
}

#[derive(Clone, Debug)]
pub struct StructuralProblem {
    pub youngs_modulus_pa: f64,
    pub poissons_ratio: f64,
    pub density_kg_m3: f64,
    pub yield_strength_pa: Option<f64>,
    pub bcs: Vec<StructuralBc>,
    /// Relative residual stopping criterion for PCG-GMG (default `1e-3` for ±20% inline speed).
    pub relative_tolerance: f64,
    /// Maximum PCG iterations.
    pub max_iterations: usize,
    /// Number of top stress hotspots to extract and map to `EntityRef` / feature regions.
    pub top_k_hotspots: usize,
}

impl StructuralProblem {
    pub fn linear_static(material: &Material, bcs: Vec<StructuralBc>) -> Result<Self> {
        let e = material.youngs_modulus_pa.ok_or_else(|| {
            BlocksError::InvalidParameter(format!(
                "material '{}' missing youngs_modulus_pa",
                material.name
            ))
        })?;
        let nu = material.poissons_ratio.ok_or_else(|| {
            BlocksError::InvalidParameter(format!(
                "material '{}' missing poissons_ratio",
                material.name
            ))
        })?;
        if !(0.0..0.495).contains(&nu) {
            return Err(BlocksError::InvalidParameter(format!(
                "poissons_ratio {nu} outside linear elastic range [0, 0.495)"
            )));
        }
        Ok(Self {
            youngs_modulus_pa: e,
            poissons_ratio: nu,
            density_kg_m3: material.density_kg_m3,
            yield_strength_pa: material.yield_strength_pa,
            bcs,
            relative_tolerance: 1e-3,
            max_iterations: 60,
            top_k_hotspots: 5,
        })
    }

    /// Reject non-physical parameters before any assembly (finite positive moduli and density,
    /// Poisson's ratio in range, a usable tolerance and iteration budget, finite BC values).
    pub fn validate(&self) -> Result<()> {
        let pos = |name: &str, v: f64| {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(BlocksError::InvalidParameter(format!(
                    "{name} = {v} must be finite and > 0"
                )))
            }
        };
        pos("youngs_modulus_pa", self.youngs_modulus_pa)?;
        pos("density_kg_m3", self.density_kg_m3)?;
        pos("relative_tolerance", self.relative_tolerance)?;
        if let Some(y) = self.yield_strength_pa {
            pos("yield_strength_pa", y)?;
        }
        if !(self.poissons_ratio.is_finite() && (0.0..0.495).contains(&self.poissons_ratio)) {
            return Err(BlocksError::InvalidParameter(format!(
                "poissons_ratio {} outside linear elastic range [0, 0.495)",
                self.poissons_ratio
            )));
        }
        if self.max_iterations == 0 {
            return Err(BlocksError::InvalidParameter(
                "max_iterations must be >= 1".into(),
            ));
        }
        for bc in &self.bcs {
            let vals: Vec<f64> = match *bc {
                StructuralBc::Fixed { .. } | StructuralBc::Symmetry { .. } => Vec::new(),
                StructuralBc::Displacement { ux, uy, uz, .. } => {
                    [ux, uy, uz].into_iter().flatten().collect()
                }
                StructuralBc::Force { force_n, .. } => force_n.to_vec(),
                StructuralBc::Pressure { pressure_pa, .. } => vec![pressure_pa],
                StructuralBc::Traction { traction_pa, .. } => traction_pa.to_vec(),
                StructuralBc::Gravity { accel_m_s2 } => accel_m_s2.to_vec(),
            };
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(BlocksError::InvalidParameter(format!(
                    "boundary condition {bc:?} carries a non-finite value"
                )));
            }
        }
        Ok(())
    }

    /// Translate Puzzle/Sprint `Feature` list into `StructuralBc`s by matching `region.name` or `entity_ref`.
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
            if !matches!(feat.feature_type, FeatureType::Gravity) && feat.targets.is_empty() {
                return Err(BlocksError::InvalidParameter(format!(
                    "structural feature '{}' ({:?}) names no target region",
                    feat.id, feat.feature_type
                )));
            }
            match feat.feature_type {
                FeatureType::Fixed => {
                    for t in &feat.targets {
                        bcs.push(StructuralBc::Fixed {
                            region_id: resolve_region(&name_to_id, t)?,
                        });
                    }
                }
                FeatureType::Displacement => {
                    let ux = feat.values.get("x").copied();
                    let uy = feat.values.get("y").copied();
                    let uz = feat.values.get("z").copied();
                    if ux.is_none() && uy.is_none() && uz.is_none() {
                        return Err(BlocksError::InvalidParameter(format!(
                            "displacement feature '{}' constrains no axis (give at least one of x, y, z)",
                            feat.id
                        )));
                    }
                    for t in &feat.targets {
                        bcs.push(StructuralBc::Displacement {
                            region_id: resolve_region(&name_to_id, t)?,
                            ux,
                            uy,
                            uz,
                        });
                    }
                }
                FeatureType::Force => {
                    let [fx, fy, fz] = sparse_vector(feat, ["x", "y", "z"])?;
                    let share = 1.0 / (feat.targets.len().max(1) as f64);
                    for t in &feat.targets {
                        bcs.push(StructuralBc::Force {
                            region_id: resolve_region(&name_to_id, t)?,
                            force_n: [fx * share, fy * share, fz * share],
                        });
                    }
                }
                FeatureType::Pressure => {
                    let p = *feat.values.get("p").ok_or_else(|| {
                        BlocksError::InvalidParameter(format!(
                            "pressure feature '{}' is missing 'p' [Pa]; no value is assumed",
                            feat.id
                        ))
                    })?;
                    for t in &feat.targets {
                        bcs.push(StructuralBc::Pressure {
                            region_id: resolve_region(&name_to_id, t)?,
                            pressure_pa: p,
                        });
                    }
                }
                FeatureType::Traction => {
                    let [tx, ty, tz] = sparse_vector(feat, ["tx", "ty", "tz"])?;
                    for t in &feat.targets {
                        bcs.push(StructuralBc::Traction {
                            region_id: resolve_region(&name_to_id, t)?,
                            traction_pa: [tx, ty, tz],
                        });
                    }
                }
                FeatureType::Gravity => {
                    // Components that are not given are zero. Nothing invents -9.81: a feature
                    // with `gx` only is gravity along X only.
                    let [gx, gy, gz] = sparse_vector(feat, ["gx", "gy", "gz"])?;
                    bcs.push(StructuralBc::Gravity {
                        accel_m_s2: [gx, gy, gz],
                    });
                }
                other => {
                    return Err(BlocksError::UnsupportedFeature {
                        physics: "solid_mechanics".into(),
                        feature: format!("{other:?}"),
                    });
                }
            }
        }
        Self::linear_static(material, bcs)
    }
}

/// Read a vector given by optional component keys. At least one component must be present
/// (a load with no values is an error, never a silent zero); absent components are zero.
fn sparse_vector(feat: &Feature, keys: [&str; 3]) -> Result<[f64; 3]> {
    if !keys.iter().any(|k| feat.values.contains_key(*k)) {
        return Err(BlocksError::InvalidParameter(format!(
            "{:?} feature '{}' has none of the values {keys:?}; no value is assumed",
            feat.feature_type, feat.id
        )));
    }
    let mut out = [0.0f64; 3];
    for (o, k) in out.iter_mut().zip(keys) {
        if let Some(&v) = feat.values.get(k) {
            if !v.is_finite() {
                return Err(BlocksError::InvalidParameter(format!(
                    "{:?} feature '{}': value '{k}' = {v} must be finite",
                    feat.feature_type, feat.id
                )));
            }
            *o = v;
        }
    }
    Ok(out)
}

fn resolve_region(map: &HashMap<&str, u16>, target: &str) -> Result<u16> {
    map.get(target).copied().ok_or_else(|| {
        BlocksError::InvalidParameter(format!("unknown structural target region '{target}'"))
    })
}
