use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceGrade {
    /// Discretization & geometry checks pass within the ±20% inline target.
    BallparkReliable,
    /// Directional trends are valid, but one or more local accuracy warnings fired.
    DirectionalOnly,
    /// Assumptions are violated (under-resolved thin wall, yield/Mach exceeded, unconverged).
    LowConfidenceEscalate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlagSeverity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsFlag {
    pub code: String,
    pub severity: FlagSeverity,
    pub message: String,
}

/// Discretisation-error estimates, in percent [%] of the reported value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EstimatedUncertainty {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_field_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_gradient_pct: Option<f32>,
    pub method: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryResolutionReport {
    /// Voxel edge length [m].
    pub voxel_size_m: f32,
    pub active_bricks: usize,
    pub active_voxels: usize,
    pub cut_voxels: usize,
    /// Thinnest sampled wall, in voxels [1] (dimensionless count).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_wall_voxels: Option<f32>,
    pub underresolved_regions: Vec<String>,
}

/// Whether the inline estimate should be followed by a full-fidelity solve, and why.
///
/// `recommended == true` means "run a full-fidelity solve before relying on the magnitudes"
/// (for example by exporting the study to Puzzle from Sprint). It does not imply that any
/// particular export or importer exists.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EscalationAdvice {
    pub recommended: bool,
    pub reason: String,
}

/// Top-K field hotspot mapped back to world space and the nearest named feature / Sprint `EntityRef`.
/// Also usable as a mesh-refinement seed by a full-fidelity solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hotspot {
    /// 1-based rank (1 = largest value).
    pub rank: usize,
    /// Name of the ranked quantity. The name fixes the SI unit of `value_si`:
    /// `von_mises_pa` [Pa], `temperature_k` [K], `velocity_mag_m_s` [m/s]
    /// (see [`crate::capabilities::hotspot_quantity_unit`]).
    pub quantity: String,
    /// Value of `quantity` in its SI unit.
    pub value_si: f64,
    /// World-space position [m].
    pub position_m: [f32; 3],
    /// Suggested refinement radius around the hotspot [m].
    pub suggested_refine_radius_m: f32,
    /// Region tag of the hotspot voxel (`0` = untagged).
    pub region_id: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_ref: Option<String>,
}

/// Structured "Honest ±20%" diagnostic payload attached to every `Blocks` solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceReport {
    pub overall_grade: ConfidenceGrade,
    pub estimated_uncertainty: EstimatedUncertainty,
    pub geometry_resolution: GeometryResolutionReport,
    pub physics_flags: Vec<PhysicsFlag>,
    pub omitted_physics: Vec<String>,
    /// Full-fidelity-solve recommendation derived from the evidence above.
    pub escalation: EscalationAdvice,
}

/// `EstimatedUncertainty::method` value meaning "no discretisation-error estimate was computed".
pub const METHOD_NOT_ESTIMATED: &str = "not_estimated";
/// The inline accuracy envelope: an estimate above this can never be `BallparkReliable`.
pub const UNCERTAINTY_ENVELOPE_PCT: f32 = 20.0;
/// Walls thinner than this many voxels are flagged `thin_wall_underresolved`.
pub const MIN_RESOLVED_WALL_VOXELS: f32 = 2.0;
/// Measurement slack of the ray-marched wall estimate (a wall of exactly 2 voxels must not be
/// flagged because of `f32` round-off in the SDF samples).
pub const WALL_VOXELS_MEASUREMENT_SLACK: f32 = 0.05;
/// Flag code attached when the thinnest sampled wall is below [`MIN_RESOLVED_WALL_VOXELS`].
pub const FLAG_THIN_WALL: &str = "thin_wall_underresolved";

impl PhysicsFlag {
    pub fn info(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            severity: FlagSeverity::Info,
            message: message.into(),
        }
    }
    pub fn warning(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            severity: FlagSeverity::Warning,
            message: message.into(),
        }
    }
    pub fn error(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            severity: FlagSeverity::Error,
            message: message.into(),
        }
    }
}

impl EstimatedUncertainty {
    /// No estimate was computed. Caps the grade at `DirectionalOnly`.
    pub fn not_estimated() -> Self {
        Self {
            primary_field_pct: None,
            peak_gradient_pct: None,
            method: METHOD_NOT_ESTIMATED.into(),
        }
    }

    /// `true` when a finite primary-field estimate backs the report.
    pub fn is_estimated(&self) -> bool {
        self.primary_field_pct.is_some_and(f32::is_finite)
    }

    /// Largest reported percentage (primary or peak-gradient), or `None` when nothing is reported.
    /// A non-finite entry yields `Some(f32::INFINITY)` so it can never pass an envelope check.
    pub fn worst_pct(&self) -> Option<f32> {
        let mut worst: Option<f32> = None;
        for p in [self.primary_field_pct, self.peak_gradient_pct]
            .into_iter()
            .flatten()
        {
            let p = if p.is_finite() {
                p.abs()
            } else {
                f32::INFINITY
            };
            worst = Some(worst.map_or(p, |w| w.max(p)));
        }
        worst
    }
}

impl GeometryResolutionReport {
    /// `true` when the thinnest sampled wall is under-resolved (fewer than 2 voxels).
    pub fn thin_wall_underresolved(&self) -> bool {
        self.min_wall_voxels.is_some_and(|w| {
            !w.is_finite() || w < MIN_RESOLVED_WALL_VOXELS - WALL_VOXELS_MEASUREMENT_SLACK
        })
    }
}

impl ConfidenceReport {
    /// Build a report whose grade and escalation text are **derived from the evidence** supplied
    /// (flags, uncertainty estimate, wall resolution) rather than chosen by the caller.
    ///
    /// Automatically attaches the `thin_wall_underresolved` Warning when
    /// `geometry.min_wall_voxels` is below two voxels.
    pub fn from_evidence(
        estimated_uncertainty: EstimatedUncertainty,
        geometry_resolution: GeometryResolutionReport,
        physics_flags: Vec<PhysicsFlag>,
        omitted_physics: Vec<String>,
    ) -> Self {
        let mut report = Self {
            overall_grade: ConfidenceGrade::LowConfidenceEscalate,
            estimated_uncertainty,
            geometry_resolution,
            physics_flags,
            omitted_physics,
            escalation: EscalationAdvice {
                recommended: true,
                reason: String::new(),
            },
        };
        report.regrade();
        report
    }

    /// Grade implied by the evidence currently in the report:
    /// - any `Error` flag (non-convergence, yield exceeded, ...) => `LowConfidenceEscalate`;
    /// - any `Warning` flag, a missing estimate, an estimate above ±20%, or a wall thinner than
    ///   two voxels => at most `DirectionalOnly`;
    /// - otherwise `BallparkReliable`.
    pub fn derive_grade(&self) -> ConfidenceGrade {
        if self
            .physics_flags
            .iter()
            .any(|f| f.severity == FlagSeverity::Error)
        {
            return ConfidenceGrade::LowConfidenceEscalate;
        }
        let warned = self
            .physics_flags
            .iter()
            .any(|f| f.severity == FlagSeverity::Warning);
        let over_envelope = self
            .estimated_uncertainty
            .worst_pct()
            .is_some_and(|p| p > UNCERTAINTY_ENVELOPE_PCT);
        if warned
            || over_envelope
            || !self.estimated_uncertainty.is_estimated()
            || self.geometry_resolution.thin_wall_underresolved()
        {
            ConfidenceGrade::DirectionalOnly
        } else {
            ConfidenceGrade::BallparkReliable
        }
    }

    /// Re-derive `overall_grade` and `escalation` after the evidence changed (for example
    /// after a two-level estimate or a patch refinement was merged in). Idempotent.
    pub fn regrade(&mut self) {
        if self.geometry_resolution.thin_wall_underresolved()
            && !self.physics_flags.iter().any(|f| f.code == FLAG_THIN_WALL)
        {
            let w = self.geometry_resolution.min_wall_voxels.unwrap_or(f32::NAN);
            let regions = if self.geometry_resolution.underresolved_regions.is_empty() {
                String::new()
            } else {
                format!(
                    " (regions: {})",
                    self.geometry_resolution.underresolved_regions.join(", ")
                )
            };
            self.physics_flags.push(PhysicsFlag::warning(
                FLAG_THIN_WALL,
                format!(
                    "Thinnest sampled wall spans {w:.2} voxels (< {MIN_RESOLVED_WALL_VOXELS}); \
                     bending stiffness and gradients there are not resolved{regions}."
                ),
            ));
        }
        if !self.estimated_uncertainty.is_estimated() {
            // A report without an estimate must never carry a stale or decorative method name
            // that reads like one was computed for the primary field.
            if self.estimated_uncertainty.primary_field_pct.is_some() {
                self.estimated_uncertainty.primary_field_pct = None;
            }
            if self.estimated_uncertainty.peak_gradient_pct.is_none() {
                self.estimated_uncertainty.method = METHOD_NOT_ESTIMATED.into();
            }
        }

        self.overall_grade = self.derive_grade();
        let mut causes: Vec<String> = Vec::new();
        let min_sev = match self.overall_grade {
            ConfidenceGrade::LowConfidenceEscalate => FlagSeverity::Error,
            _ => FlagSeverity::Warning,
        };
        for f in &self.physics_flags {
            let relevant = match min_sev {
                FlagSeverity::Error => f.severity == FlagSeverity::Error,
                _ => f.severity != FlagSeverity::Info,
            };
            if relevant {
                causes.push(format!("{}: {}", f.code, f.message));
            }
        }
        if !self.estimated_uncertainty.is_estimated() {
            causes.push("no discretisation-error estimate was computed".into());
        } else if let Some(p) = self.estimated_uncertainty.worst_pct()
            && p > UNCERTAINTY_ENVELOPE_PCT
        {
            causes.push(format!(
                "estimated uncertainty {p:.1}% exceeds the ±{UNCERTAINTY_ENVELOPE_PCT:.0}% envelope"
            ));
        }
        self.escalation = match self.overall_grade {
            ConfidenceGrade::BallparkReliable => EscalationAdvice {
                recommended: false,
                reason: format!(
                    "Converged; estimated uncertainty {:.1}% ({}) is within the ±{:.0}% envelope and no accuracy warnings fired.",
                    self.estimated_uncertainty.worst_pct().unwrap_or(0.0),
                    self.estimated_uncertainty.method,
                    UNCERTAINTY_ENVELOPE_PCT
                ),
            },
            ConfidenceGrade::DirectionalOnly => EscalationAdvice {
                recommended: true,
                reason: format!(
                    "Not verified within ±{:.0}%; run a full-fidelity solve before relying on magnitudes. {}",
                    UNCERTAINTY_ENVELOPE_PCT,
                    causes.join("; ")
                ),
            },
            ConfidenceGrade::LowConfidenceEscalate => EscalationAdvice {
                recommended: true,
                reason: format!("A full-fidelity solve is needed: {}", causes.join("; ")),
            },
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom(min_wall: Option<f32>) -> GeometryResolutionReport {
        GeometryResolutionReport {
            voxel_size_m: 1e-3,
            active_bricks: 1,
            active_voxels: 512,
            cut_voxels: 100,
            min_wall_voxels: min_wall,
            underresolved_regions: Vec::new(),
        }
    }

    fn est(primary: Option<f32>, peak: Option<f32>) -> EstimatedUncertainty {
        EstimatedUncertainty {
            primary_field_pct: primary,
            peak_gradient_pct: peak,
            method: "two_level".into(),
        }
    }

    #[test]
    fn missing_estimate_caps_grade_at_directional_only_and_says_not_estimated() {
        let r = ConfidenceReport::from_evidence(
            EstimatedUncertainty::not_estimated(),
            geom(Some(6.0)),
            vec![],
            vec![],
        );
        assert_eq!(r.overall_grade, ConfidenceGrade::DirectionalOnly);
        assert_eq!(r.estimated_uncertainty.method, METHOD_NOT_ESTIMATED);
        assert!(r.estimated_uncertainty.primary_field_pct.is_none());
        assert!(r.escalation.recommended);
        assert!(!r.escalation.reason.contains("well within"));
        assert!(
            r.escalation
                .reason
                .contains("no discretisation-error estimate")
        );
    }

    #[test]
    fn only_a_supported_in_envelope_estimate_is_ballpark_reliable() {
        let ok = ConfidenceReport::from_evidence(
            est(Some(4.0), Some(12.0)),
            geom(Some(5.0)),
            vec![],
            vec![],
        );
        assert_eq!(ok.overall_grade, ConfidenceGrade::BallparkReliable);
        assert!(!ok.escalation.recommended);
        assert!(ok.escalation.reason.contains("12.0%"));

        // The model's own estimate says 100% => cannot be ballpark, whatever else is true.
        let over = ConfidenceReport::from_evidence(
            est(Some(100.0), None),
            geom(Some(5.0)),
            vec![],
            vec![],
        );
        assert_eq!(over.overall_grade, ConfidenceGrade::DirectionalOnly);
        assert!(over.escalation.reason.contains("exceeds"));

        let peak_over =
            ConfidenceReport::from_evidence(est(Some(3.0), Some(35.0)), geom(None), vec![], vec![]);
        assert_eq!(peak_over.overall_grade, ConfidenceGrade::DirectionalOnly);

        let nan =
            ConfidenceReport::from_evidence(est(Some(f32::NAN), None), geom(None), vec![], vec![]);
        assert_ne!(nan.overall_grade, ConfidenceGrade::BallparkReliable);
    }

    #[test]
    fn one_voxel_wall_is_flagged_and_downgraded_but_exactly_two_voxels_is_not() {
        let thin =
            ConfidenceReport::from_evidence(est(Some(2.0), None), geom(Some(1.0)), vec![], vec![]);
        assert_eq!(thin.overall_grade, ConfidenceGrade::DirectionalOnly);
        assert!(thin.physics_flags.iter().any(|f| f.code == FLAG_THIN_WALL));

        let two = ConfidenceReport::from_evidence(
            est(Some(2.0), None),
            geom(Some(1.999)),
            vec![],
            vec![],
        );
        assert_eq!(two.overall_grade, ConfidenceGrade::BallparkReliable);
        assert!(!two.physics_flags.iter().any(|f| f.code == FLAG_THIN_WALL));
    }

    #[test]
    fn error_flag_escalates_and_warning_flag_downgrades() {
        let e = ConfidenceReport::from_evidence(
            est(Some(1.0), None),
            geom(Some(8.0)),
            vec![PhysicsFlag::error(
                "structural_unconverged",
                "stopped at 1e-1",
            )],
            vec![],
        );
        assert_eq!(e.overall_grade, ConfidenceGrade::LowConfidenceEscalate);
        assert!(e.escalation.reason.contains("structural_unconverged"));

        let w = ConfidenceReport::from_evidence(
            est(Some(1.0), None),
            geom(Some(8.0)),
            vec![PhysicsFlag::warning("near_yield", "90% of yield")],
            vec![],
        );
        assert_eq!(w.overall_grade, ConfidenceGrade::DirectionalOnly);

        let i = ConfidenceReport::from_evidence(
            est(Some(1.0), None),
            geom(Some(8.0)),
            vec![PhysicsFlag::info("note", "fyi")],
            vec![],
        );
        assert_eq!(i.overall_grade, ConfidenceGrade::BallparkReliable);
    }

    #[test]
    fn escalation_is_the_json_key_and_never_mentions_a_puzzle_handoff() {
        for flags in [
            vec![],
            vec![PhysicsFlag::warning("w", "warn")],
            vec![PhysicsFlag::error("e", "err")],
        ] {
            let r = ConfidenceReport::from_evidence(
                est(Some(4.0), None),
                geom(Some(5.0)),
                flags,
                vec![],
            );
            let v = serde_json::to_value(&r).unwrap();
            assert!(v.get("escalation").is_some());
            assert!(v.get("ready_for_puzzle").is_none());
            assert!(
                !r.escalation.reason.contains("Puzzle"),
                "{}",
                r.escalation.reason
            );
            let back: ConfidenceReport = serde_json::from_value(v).unwrap();
            assert_eq!(back, r);
        }
        // The old key is not accepted as an alias.
        let mut v = serde_json::to_value(ConfidenceReport::from_evidence(
            est(Some(4.0), None),
            geom(Some(5.0)),
            vec![],
            vec![],
        ))
        .unwrap();
        let obj = v.as_object_mut().unwrap();
        let adv = obj.remove("escalation").unwrap();
        obj.insert("ready_for_puzzle".into(), adv);
        assert!(serde_json::from_value::<ConfidenceReport>(v).is_err());
    }

    #[test]
    fn regrade_is_idempotent_and_tracks_merged_evidence() {
        let mut r = ConfidenceReport::from_evidence(
            EstimatedUncertainty::not_estimated(),
            geom(Some(1.2)),
            vec![],
            vec![],
        );
        let before = r.clone();
        r.regrade();
        assert_eq!(r, before);
        r.estimated_uncertainty = est(Some(5.0), None);
        r.geometry_resolution.min_wall_voxels = Some(4.0);
        r.physics_flags.retain(|f| f.code != FLAG_THIN_WALL);
        r.regrade();
        assert_eq!(r.overall_grade, ConfidenceGrade::BallparkReliable);
    }
}
