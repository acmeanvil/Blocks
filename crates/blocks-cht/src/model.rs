//! Conjugate Heat Transfer problem definition & boundary conditions.

use blocks_core::{BlocksError, Material, Result};
use blocks_fluid::{DomainFace, FluidProblem};

/// Thermal boundary conditions for the coupled solid + fluid energy equation.
#[derive(Clone, Debug)]
pub enum ChtThermalBc {
    /// Prescribed fluid inlet temperature `T_in` [K] on an outer domain face (typically the `VelocityInlet` face).
    InletTemperature { face: DomainFace, temp_k: f64 },
    /// Advective outflow (`dT/dn = 0`) on an outer domain face (typically the `PressureOutlet` face).
    Outlet { face: DomainFace },
    /// Uniform heat flux `q''` [W/m²] applied into solid voxels touching an outer domain face (e.g. heatsink base).
    SolidFaceHeatFlux { face: DomainFace, q_w_m2: f64 },
    /// Total thermal power `Q` [W] applied uniformly across all solid voxels touching an outer domain face.
    SolidFacePower { face: DomainFace, power_w: f64 },
    /// Prescribed solid temperature `T` [K] on solid voxels touching an outer domain face.
    SolidFaceTemperature { face: DomainFace, temp_k: f64 },
    /// Uniform heat flux `q''` [W/m²] on cut-boundary solid voxels with matching `region_id`.
    RegionHeatFlux { region_id: u16, q_w_m2: f64 },
    /// Prescribed temperature `T` [K] on solid voxels with matching `region_id`.
    RegionTemperature { region_id: u16, temp_k: f64 },
    /// Volumetric internal heat generation `q'''` [W/m³] throughout the solid volume.
    SolidVolumetricHeat { q_w_m3: f64 },
}

/// Complete coupled CHT problem combining fluid momentum (`FluidProblem`) and solid+fluid energy.
#[derive(Clone, Debug)]
pub struct ChtProblem {
    pub fluid: FluidProblem,
    /// Solid thermal conductivity `k_s` [W/(m*K)].
    pub solid_k_w_mk: f64,
    /// Fluid thermal conductivity `k_f` [W/(m*K)].
    pub fluid_k_w_mk: f64,
    /// Fluid volumetric heat capacity `rho_f * c_p_f` [J/(m^3*K)].
    pub fluid_rho_cp_j_m3k: f64,
    /// Ambient / reference fluid inlet temperature `T_ref` [K] (used for initialization & bulk rise).
    pub t_ref_k: f64,
    /// Thermal boundary conditions on solid and fluid boundaries.
    pub thermal_bcs: Vec<ChtThermalBc>,
    /// Relative residual stopping criterion for monolithic BiCGSTAB-GMG energy solve.
    pub energy_tolerance: f64,
    /// Maximum BiCGSTAB iterations.
    pub energy_max_iterations: usize,
    /// Use `2h -> h` grid sequencing for the LBM momentum phase.
    pub fluid_sequenced: bool,
}

impl ChtProblem {
    pub fn new(
        solid_material: &Material,
        fluid_material: &Material,
        fluid: FluidProblem,
        t_ref_k: f64,
        thermal_bcs: Vec<ChtThermalBc>,
    ) -> Result<Self> {
        let solid_k = solid_material.thermal_conductivity_w_mk.ok_or_else(|| {
            BlocksError::InvalidParameter(format!(
                "solid material '{}' missing thermal_conductivity_w_mk",
                solid_material.name
            ))
        })?;
        let fluid_k = fluid_material.thermal_conductivity_w_mk.ok_or_else(|| {
            BlocksError::InvalidParameter(format!(
                "fluid material '{}' missing thermal_conductivity_w_mk",
                fluid_material.name
            ))
        })?;
        let fluid_cp = fluid_material.specific_heat_j_kgk.ok_or_else(|| {
            BlocksError::InvalidParameter(format!(
                "fluid material '{}' missing specific_heat_j_kgk",
                fluid_material.name
            ))
        })?;
        Ok(Self {
            fluid,
            solid_k_w_mk: solid_k,
            fluid_k_w_mk: fluid_k,
            fluid_rho_cp_j_m3k: fluid_material.density_kg_m3 * fluid_cp,
            t_ref_k,
            thermal_bcs,
            energy_tolerance: 1e-6,
            energy_max_iterations: 80,
            fluid_sequenced: false,
        })
    }

    /// Reject non-physical parameters, non-finite thermal BC values and duplicate inlet/outlet
    /// thermal conditions (a duplicate used to overwrite the earlier one silently).
    pub fn validate(&self) -> Result<()> {
        self.fluid.validate()?;
        let pos = |name: &str, v: f64| {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(BlocksError::InvalidParameter(format!(
                    "{name} = {v} must be finite and > 0"
                )))
            }
        };
        pos("solid_k_w_mk", self.solid_k_w_mk)?;
        pos("fluid_k_w_mk", self.fluid_k_w_mk)?;
        pos("fluid_rho_cp_j_m3k", self.fluid_rho_cp_j_m3k)?;
        pos("t_ref_k", self.t_ref_k)?;
        pos("energy_tolerance", self.energy_tolerance)?;
        if self.energy_max_iterations == 0 {
            return Err(BlocksError::InvalidParameter(
                "energy_max_iterations must be >= 1".into(),
            ));
        }
        let (mut inlets, mut outlets) = (0usize, 0usize);
        for bc in &self.thermal_bcs {
            let ok = match *bc {
                ChtThermalBc::InletTemperature { temp_k, .. } => {
                    inlets += 1;
                    temp_k.is_finite() && temp_k > 0.0
                }
                ChtThermalBc::Outlet { .. } => {
                    outlets += 1;
                    true
                }
                ChtThermalBc::SolidFaceTemperature { temp_k, .. }
                | ChtThermalBc::RegionTemperature { temp_k, .. } => {
                    temp_k.is_finite() && temp_k > 0.0
                }
                ChtThermalBc::SolidFaceHeatFlux { q_w_m2, .. }
                | ChtThermalBc::RegionHeatFlux { q_w_m2, .. } => q_w_m2.is_finite(),
                ChtThermalBc::SolidFacePower { power_w, .. } => power_w.is_finite(),
                ChtThermalBc::SolidVolumetricHeat { q_w_m3 } => q_w_m3.is_finite(),
            };
            if !ok {
                return Err(BlocksError::InvalidParameter(format!(
                    "CHT thermal boundary condition {bc:?} carries a non-physical value"
                )));
            }
        }
        if inlets > 1 || outlets > 1 {
            return Err(BlocksError::InvalidParameter(format!(
                "{inlets} inlet temperatures and {outlets} thermal outlets given; at most one of each is supported"
            )));
        }
        if inlets != 1 {
            return Err(BlocksError::IllPosed(
                "a CHT study needs exactly one inlet temperature: it is the only temperature reference of the coupled energy equation".into(),
            ));
        }
        Ok(())
    }
}
