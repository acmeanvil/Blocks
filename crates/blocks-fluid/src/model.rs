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

impl DomainFace {
    /// All six faces, in `code()` order.
    pub const ALL: [DomainFace; 6] = [
        DomainFace::XMin,
        DomainFace::XMax,
        DomainFace::YMin,
        DomainFace::YMax,
        DomainFace::ZMin,
        DomainFace::ZMax,
    ];

    /// Stable code shared with the WGSL kernel: `2 * axis + (1 if max face)`.
    pub const fn code(self) -> u32 {
        match self {
            DomainFace::XMin => 0,
            DomainFace::XMax => 1,
            DomainFace::YMin => 2,
            DomainFace::YMax => 3,
            DomainFace::ZMin => 4,
            DomainFace::ZMax => 5,
        }
    }

    /// Axis the face is normal to (`0 = X`, `1 = Y`, `2 = Z`).
    pub const fn axis(self) -> usize {
        (self.code() / 2) as usize
    }

    /// Sign of the outward normal along `axis()`: `-1` for a min face, `+1` for a max face.
    pub const fn outward_sign(self) -> i32 {
        if self.code().is_multiple_of(2) { -1 } else { 1 }
    }

    /// The `x_min` ... `z_max` name used in study specs.
    pub const fn name(self) -> &'static str {
        match self {
            DomainFace::XMin => "x_min",
            DomainFace::XMax => "x_max",
            DomainFace::YMin => "y_min",
            DomainFace::YMax => "y_max",
            DomainFace::ZMin => "z_min",
            DomainFace::ZMax => "z_max",
        }
    }
}

#[derive(Clone, Debug)]
pub enum FluidBc {
    /// Prescribed velocity vector `[ux, uy, uz]` [m/s] on an outer domain face.
    VelocityInlet {
        face: DomainFace,
        velocity_m_s: [f32; 3],
    },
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
    /// Kinematic viscosity actually simulated [m^2/s]. Equal to the material's unless a
    /// stabilising floor was applied with [`FluidProblem::with_effective_viscosity`]; the solver
    /// always reports the ratio to `physical_kinematic_viscosity_m2_s`.
    pub kinematic_viscosity_m2_s: f64,
    /// The fluid's real kinematic viscosity `nu = mu / rho` [m^2/s] from the material.
    pub physical_kinematic_viscosity_m2_s: f64,
    /// Characteristic speed [m/s] used for the reported Reynolds numbers (inlet speed).
    pub characteristic_velocity_m_s: Option<f64>,
    /// Characteristic length [m] used for the reported Reynolds numbers.
    pub characteristic_length_m: Option<f64>,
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
            physical_kinematic_viscosity_m2_s: nu,
            characteristic_velocity_m_s: None,
            characteristic_length_m: None,
            body_accel_m_s2: [0.0; 3],
            bcs,
            config,
        })
    }

    pub fn with_body_accel(mut self, accel_m_s2: [f64; 3]) -> Self {
        self.body_accel_m_s2 = accel_m_s2;
        self
    }

    /// Simulate with `nu_eff` instead of the material viscosity (a coarse-grid stabilising
    /// floor). The physical value is kept so the solver can report `nu_eff / nu_phys`, the
    /// effective Reynolds number and a downgrade when the ratio exceeds
    /// [`VISCOSITY_RATIO_WARN`].
    pub fn with_effective_viscosity(mut self, nu_eff_m2_s: f64) -> Self {
        self.kinematic_viscosity_m2_s = nu_eff_m2_s;
        self
    }

    /// Scales used for the reported Reynolds numbers `Re = U L / nu`.
    pub fn with_reynolds_scales(mut self, velocity_m_s: f64, length_m: f64) -> Self {
        self.characteristic_velocity_m_s = Some(velocity_m_s);
        self.characteristic_length_m = Some(length_m);
        self
    }

    /// `nu_eff / nu_phys` (1.0 when the material viscosity is simulated as is).
    pub fn viscosity_ratio(&self) -> f64 {
        self.kinematic_viscosity_m2_s / self.physical_kinematic_viscosity_m2_s
    }

    /// Number of LBM steps needed for `passes` flow-through times of a domain of streamwise
    /// length `domain_length_m` at speed `velocity_m_s` on spacing `dx`.
    pub fn flow_through_steps(
        &self,
        dx: f64,
        domain_length_m: f64,
        velocity_m_s: f64,
        passes: f64,
    ) -> usize {
        let dt = self.lattice_scales(dx).dt;
        let t_flow = domain_length_m / velocity_m_s.abs().max(1e-30);
        let steps = (passes * t_flow / dt).ceil();
        if steps.is_finite() && steps >= 1.0 {
            steps.min(usize::MAX as f64) as usize
        } else {
            1
        }
    }

    /// Reject non-physical parameters before any lattice is allocated.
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
        pos("density_kg_m3", self.density_kg_m3)?;
        pos("kinematic_viscosity_m2_s", self.kinematic_viscosity_m2_s)?;
        pos(
            "physical_kinematic_viscosity_m2_s",
            self.physical_kinematic_viscosity_m2_s,
        )?;
        pos("steady_tolerance", self.config.steady_tolerance)?;
        if !(self.config.tau_plus.is_finite() && self.config.tau_plus > 0.502) {
            return Err(BlocksError::InvalidParameter(format!(
                "LBM tau_plus = {} must be finite and > 0.502",
                self.config.tau_plus
            )));
        }
        if !(self.config.smagorinsky_cs.is_finite() && self.config.smagorinsky_cs >= 0.0) {
            return Err(BlocksError::InvalidParameter(
                "smagorinsky_cs must be finite and >= 0".into(),
            ));
        }
        if self.config.max_steps == 0 {
            return Err(BlocksError::InvalidParameter(
                "LBM max_steps must be >= 1".into(),
            ));
        }
        if self.body_accel_m_s2.iter().any(|a| !a.is_finite()) {
            return Err(BlocksError::InvalidParameter(
                "body acceleration must be finite".into(),
            ));
        }
        for bc in &self.bcs {
            match *bc {
                FluidBc::VelocityInlet { velocity_m_s, .. } => {
                    if velocity_m_s.iter().any(|v| !v.is_finite()) {
                        return Err(BlocksError::InvalidParameter(
                            "inlet velocity must be finite".into(),
                        ));
                    }
                }
                FluidBc::PressureOutlet { pressure_pa, .. } => {
                    if !pressure_pa.is_finite() {
                        return Err(BlocksError::InvalidParameter(
                            "outlet pressure must be finite".into(),
                        ));
                    }
                }
                FluidBc::Periodic { axis } => {
                    if axis > 2 {
                        return Err(BlocksError::InvalidParameter(format!(
                            "periodic axis {axis} must be 0, 1 or 2"
                        )));
                    }
                }
                FluidBc::Symmetry { .. } => {}
            }
        }
        Ok(())
    }

    /// Resolve the open boundaries the kernels can actually apply (N-6). The inlet and the
    /// outlet may sit on any two different domain faces. Errors instead of silently keeping the
    /// last duplicate, ignoring symmetry, or accepting an inlet that blows outward.
    pub fn open_boundaries(&self) -> Result<OpenBoundaries> {
        let mut out = OpenBoundaries::default();
        for bc in &self.bcs {
            match *bc {
                FluidBc::Periodic { axis } => out.periodic[axis as usize] = true,
                FluidBc::VelocityInlet { face, velocity_m_s } => {
                    if out.inlet.is_some() {
                        return Err(BlocksError::InvalidParameter(
                            "more than one velocity inlet given; exactly one is supported (duplicates are not merged)".into(),
                        ));
                    }
                    out.inlet = Some((face, velocity_m_s));
                }
                FluidBc::PressureOutlet { face, pressure_pa } => {
                    if out.outlet.is_some() {
                        return Err(BlocksError::InvalidParameter(
                            "more than one pressure outlet given; exactly one is supported (duplicates are not merged)".into(),
                        ));
                    }
                    out.outlet = Some((face, pressure_pa));
                }
                FluidBc::Symmetry { face } => {
                    return Err(BlocksError::UnsupportedFeature {
                        physics: "fluid_flow".into(),
                        feature: format!(
                            "free-slip symmetry on {face:?}: not implemented in the LBM kernels (it would silently behave as a no-slip wall)"
                        ),
                    });
                }
            }
        }
        if out.inlet.is_some() != out.outlet.is_some() {
            return Err(BlocksError::IllPosed(
                "a velocity inlet needs a pressure outlet (and vice versa); mass cannot leave or enter the domain otherwise".into(),
            ));
        }
        if let (Some((inlet, velocity)), Some((outlet, _))) = (out.inlet, out.outlet) {
            if inlet == outlet {
                return Err(BlocksError::InvalidParameter(format!(
                    "the velocity inlet and the pressure outlet are both on {}; they need different domain faces",
                    inlet.name()
                )));
            }
            for face in [inlet, outlet] {
                if out.periodic[face.axis()] {
                    return Err(BlocksError::InvalidParameter(format!(
                        "axis {} cannot be periodic and carry an open boundary on {} at the same time",
                        ["X", "Y", "Z"][face.axis()],
                        face.name()
                    )));
                }
            }
            // The inlet closure solves for the density from the populations leaving through
            // the face, which needs the prescribed velocity to point into the domain.
            let inward = -(inlet.outward_sign() as f32) * velocity[inlet.axis()];
            if inward.is_nan() || inward <= 0.0 {
                return Err(BlocksError::InvalidParameter(format!(
                    "the inlet velocity {velocity:?} m/s does not point into the domain through {}; its component along the inward normal must be positive",
                    inlet.name()
                )));
            }
        }
        let driven = out.inlet.is_some() || self.body_accel_m_s2.iter().any(|&a| a != 0.0);
        if !driven {
            return Err(BlocksError::IllPosed(
                "nothing drives the flow: no velocity inlet and no body acceleration".into(),
            ));
        }
        Ok(out)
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

/// `nu_eff / nu_phys` above which the artificial viscosity is flagged and the grade downgraded.
pub const VISCOSITY_RATIO_WARN: f64 = 1.5;

/// The open boundaries and periodic axes the LBM kernels will apply.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpenBoundaries {
    pub periodic: [bool; 3],
    pub inlet: Option<(DomainFace, [f32; 3])>,
    pub outlet: Option<(DomainFace, f32)>,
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
