//! Fluid problem definition, lattice unit scaling, and boundary condition specifications.

use blocks_core::{BlocksError, Material, Result};

/// Boundary face index on the outer domain box (`-X, +X, -Y, +Y, -Z, +Z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainFace {
    XMin,
    XMax,
    YMin,
    YMax,
    ZMin,
    ZMax,
}

#[derive(Clone, Debug)]
pub enum FluidBc {
    /// Prescribed velocity vector `[ux, uy, uz]` [m/s] on an outer domain face.
    VelocityInlet { face: DomainFace, velocity_m_s: [f32; 3] },
    /// Prescribed gauge pressure `p` [Pa] on an outer domain face.
    PressureOutlet { face: DomainFace, pressure_pa: f32 },
    /// Periodic wrap along an axis (`0 = X`, `1 = Y`, `2 = Z`) — ideal for fully-developed pipe/duct benchmarks.
    Periodic { axis: u8 },
    /// Free-slip symmetry plane on an outer domain face.
    Symmetry { face: DomainFace },
}

#[derive(Clone, Debug)]
pub struct LbmConfig {
    /// Target lattice relaxation time `tau_plus` (> 0.505; default `0.8` for crisp stability & low Mach).
    pub tau_plus: f32,
    /// Smagorinsky LES constant `C_s` (default `0.12` for turbulent robustness; set `0.0` for exact laminar tests).
    pub smagorinsky_cs: f32,
    /// Maximum number of LBM timesteps.
    pub max_steps: usize,
    /// Convergence check interval in steps.
    pub check_interval: usize,
    /// Relative change in RMS velocity between checks to declare steady state.
    pub steady_tolerance: f64,
    /// Enable Bouzidi sub-voxel curved-wall interpolation using the SDF.
    pub bouzidi_curved_walls: bool,
}

impl LbmConfig {
    /// Automatically compute a stable low-Mach `tau_plus` from physical viscosity `nu_phys` [m^2/s],
    /// voxel spacing `dx` [m], characteristic speed `u_char` [m/s], and target Mach number
    /// (typically `0.05..=0.10`, safely below the `0.25` weakly-compressible limit).
    pub fn for_characteristic_velocity(
        nu_phys: f64,
        dx: f64,
        u_char: f64,
        target_mach: f64,
    ) -> Self {
        let u_lat = (target_mach / 3.0f64.sqrt()).clamp(1e-3, 0.12);
        let dt = u_lat * dx / u_char.max(1e-9);
        let nu_lat = nu_phys * dt / (dx * dx);
        let tau_plus = (3.0 * nu_lat + 0.5).clamp(0.505, 1.8) as f32;
        Self {
            tau_plus,
            ..Self::default()
        }
    }
}

impl Default for LbmConfig {
    fn default() -> Self {
        Self {
            tau_plus: 0.8,
            smagorinsky_cs: 0.12,
            max_steps: 2000,
            check_interval: 100,
            steady_tolerance: 1e-4,
            bouzidi_curved_walls: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FluidProblem {
    /// Fluid density `rho` [kg/m^3].
    pub density_kg_m3: f64,
    /// Kinematic viscosity `nu = mu / rho` [m^2/s].
    pub kinematic_viscosity_m2_s: f64,
    /// Optional uniform body acceleration `[ax, ay, az]` [m/s^2] (e.g., `-dP/dx / rho` for periodic pipes).
    pub body_accel_m_s2: [f64; 3],
    pub bcs: Vec<FluidBc>,
    pub config: LbmConfig,
}

impl FluidProblem {
    pub fn new(material: &Material, bcs: Vec<FluidBc>, config: LbmConfig) -> Result<Self> {
        let nu = material.kinematic_viscosity_m2_s().ok_or_else(|| {
            BlocksError::InvalidParameter(format!(
                "fluid material '{}' missing dynamic_viscosity_pa_s",
                material.name
            ))
        })?;
        if config.tau_plus <= 0.502 {
            return Err(BlocksError::InvalidParameter(
                "LBM tau_plus must be > 0.502 for stability".into(),
            ));
        }
        Ok(Self {
            density_kg_m3: material.density_kg_m3,
            kinematic_viscosity_m2_s: nu,
            body_accel_m_s2: [0.0; 3],
            bcs,
            config,
        })
    }

    pub fn with_body_accel(mut self, accel_m_s2: [f64; 3]) -> Self {
        self.body_accel_m_s2 = accel_m_s2;
        self
    }

    /// Acoustic/diffusive lattice unit conversion factors from `voxel_size = dx` and `tau_plus`:
    /// `nu_lat = (tau_plus - 0.5) / 3`, `dt = nu_lat * dx^2 / nu_phys`, `u_scale = dx / dt`.
    pub fn lattice_scales(&self, dx: f64) -> LatticeScales {
        let nu_lat = (self.config.tau_plus as f64 - 0.5) / 3.0;
        let dt = nu_lat * dx * dx / self.kinematic_viscosity_m2_s;
        let u_scale = dx / dt; // multiply lattice u by u_scale -> physical m/s
        let p_scale = self.density_kg_m3 * u_scale * u_scale; // delta_p = (drho / 3) * p_scale
        let accel_scale = dx / (dt * dt);
        LatticeScales {
            dx,
            dt,
            nu_lat,
            u_scale,
            p_scale,
            accel_scale,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LatticeScales {
    pub dx: f64,
    pub dt: f64,
    pub nu_lat: f64,
    pub u_scale: f64,
    pub p_scale: f64,
    pub accel_scale: f64,
}
