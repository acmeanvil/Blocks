//! Choosing a voxel size before a solve.
//!
//! Two limits bound the size: it must be small enough to put [`TARGET_VOXELS_ACROSS`] voxels
//! through the thinnest section, and large enough for the solve to fit the memory budget. Where
//! the two cross, a uniform grid cannot represent the part and the plan says which faces are
//! too thin.
//!
//! The constants come from cantilever and shouldered-shaft solves at two orientations. Bending
//! deflection is within about 8 % at 8 voxels across and about 19 % at 4. The stress in a fillet
//! reads 20-30 % low until its radius spans about 4 voxels; hotspot patch refinement halves the
//! voxel size, so 2 voxels per radius on the global grid is enough when refinement is on.

use blocks_core::{BlocksError, Physics, Result};
use blocks_geometry::{GeometrySource, SectionSurvey};
use blocks_grid::BRICK_DIM;
use serde::{Deserialize, Serialize};

use crate::session::{SOLID_SLOT_BYTES, solid_bytes, thermal_bytes};
use crate::types::GeometrySourceSpec;

/// Voxels through the thinnest section that a plan aims for.
pub const TARGET_VOXELS_ACROSS: f64 = 8.0;
/// Below this many voxels through a section, its bending stiffness is not usable.
pub const MIN_VOXELS_ACROSS: f64 = 4.0;
/// Voxels per fillet radius, with hotspot refinement.
pub const TARGET_VOXELS_PER_RADIUS: f64 = 2.0;
/// A plan goes finer than the targets while the solve stays below this many voxels...
const SPARE_VOXELS: f64 = 100_000.0;
/// ...but not beyond this many through the thinnest section.
const MAX_SPARE_VOXELS_ACROSS: f64 = 16.0;
/// Fillets alone do not push a plan beyond this many voxels: a cosmetic radius on a large part
/// would otherwise decide the cost of the solve. The plan reports them as unresolved.
const FILLET_VOXEL_BUDGET: f64 = 400_000.0;
/// Share of the memory budget a plan uses; the estimate is made before the grid exists.
const MEMORY_HEADROOM: f64 = 0.85;
const MAX_THIN_REGIONS: usize = 8;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedRadius {
    pub name: String,
    pub radius_m: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoxelPlanRequest {
    pub source: GeometrySourceSpec,
    /// `solid_mechanics` or `heat_transfer`; a flow grid is sized by its domain instead.
    pub physics: Physics,
    #[serde(default)]
    pub modal_modes: usize,
    /// Assess this voxel size [m] instead of choosing one.
    #[serde(default)]
    pub voxel_size_m: Option<f64>,
    /// Inside (concave) radii, which concentrate stress. The mesh does not carry them.
    #[serde(default)]
    pub concave_radii: Vec<NamedRadius>,
    /// Largest bounding grid the client can read fields on.
    #[serde(default)]
    pub max_grid_voxels: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoxelPlanVerdict {
    /// At least [`TARGET_VOXELS_ACROSS`] voxels through the thinnest section.
    Resolved,
    /// Between [`MIN_VOXELS_ACROSS`] and the target.
    Marginal,
    /// Fewer than [`MIN_VOXELS_ACROSS`]: a full-fidelity solver is the right tool.
    Unresolved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoxelPlanLimit {
    /// The thinnest section set the size.
    Section,
    /// The smallest inside radius set the size.
    Radius,
    /// The targets were met with voxels to spare.
    SpareCapacity,
    /// Memory or grid size stopped it from being as small as the section needs.
    Capacity,
    /// The caller gave the size.
    Requested,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SectionAtVoxelSize {
    /// `EntityRef` or region name.
    pub region: String,
    pub thickness_m: f64,
    pub voxels: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RadiusAtVoxelSize {
    pub name: String,
    pub radius_m: f64,
    pub voxels: f64,
    pub resolved: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoxelPlan {
    pub voxel_size_m: f64,
    pub verdict: VoxelPlanVerdict,
    pub limited_by: VoxelPlanLimit,
    pub target_voxels_across: f64,
    pub thinnest: SectionAtVoxelSize,
    /// Regions with fewer than the target number of voxels behind them, thinnest first.
    pub thin_regions: Vec<SectionAtVoxelSize>,
    pub smallest_radius: Option<RadiusAtVoxelSize>,
    /// Smallest voxel size [m] that fits the budget.
    pub min_voxel_size_m: f64,
    /// Whether `voxel_size_m` fits the budget (always true for a size the plan chose).
    pub fits: bool,
    pub estimated_voxels: u64,
    pub estimated_memory_bytes: u64,
    pub memory_budget_bytes: u64,
}

struct Cost {
    active: f64,
    bytes: f64,
    grid: f64,
}

/// Expected cost of a uniform grid, from the solid's volume and area (a cube of edge `e` placed
/// at random meets a body about `V / e^3 + 0.75 A / e^2` times).
fn cost(
    survey: &SectionSurvey,
    size: [f32; 3],
    h: f64,
    physics: Physics,
    modal_modes: usize,
) -> Cost {
    let cells = |e: f64| survey.volume_m3 / e.powi(3) + 0.75 * survey.area_m2 / e.powi(2);
    let edge = h * BRICK_DIM as f64;
    let grid = crate::session::bounding_slots(size, h as f32, 2.371);
    let slots = (cells(edge).max(1.0) * (BRICK_DIM as f64).powi(3)).min(grid);
    let active = cells(h).min(slots);
    let working = if physics == Physics::HeatTransfer {
        thermal_bytes(slots as usize)
    } else {
        solid_bytes(slots as usize, active as usize, modal_modes)
    };
    Cost {
        active,
        bytes: slots * SOLID_SLOT_BYTES as f64 + working as f64,
        grid,
    }
}

/// Smallest `h` in `[lo, hi]` for which `ok` holds, `ok` being false below it and true above.
fn smallest(lo: f64, hi: f64, ok: impl Fn(f64) -> bool) -> f64 {
    let (mut lo, mut hi) = (lo.ln(), hi.ln());
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if ok(mid.exp()) { hi = mid } else { lo = mid }
    }
    hi.exp()
}

/// Three significant digits, rounded toward the side that keeps the limit that set the size.
fn tidy(h: f64, up: bool) -> f64 {
    let unit = 10f64.powi(h.log10().floor() as i32 - 2);
    let n = h / unit;
    (if up {
        (n - 1e-6).ceil()
    } else {
        (n + 1e-6).floor()
    }) * unit
}

pub(crate) fn plan_voxel_size(
    source: &dyn GeometrySource,
    req: &VoxelPlanRequest,
    budget_bytes: usize,
) -> Result<VoxelPlan> {
    if !matches!(req.physics, Physics::SolidMechanics | Physics::HeatTransfer) {
        return Err(BlocksError::InvalidParameter(
            "a voxel plan covers solid_mechanics and heat_transfer; a flow grid is sized by its domain".into(),
        ));
    }
    for (name, v) in req
        .concave_radii
        .iter()
        .map(|r| (r.name.as_str(), r.radius_m))
        .chain(req.voxel_size_m.map(|h| ("voxel_size_m", h)))
    {
        if !(v.is_finite() && v > 0.0) {
            return Err(BlocksError::InvalidParameter(format!(
                "{name} = {v} must be finite and > 0"
            )));
        }
    }
    let survey = source.section_survey().ok_or_else(|| {
        BlocksError::InvalidParameter("sections can only be measured on a surface mesh".into())
    })?;
    let thin = survey.regions.first().ok_or_else(|| {
        BlocksError::InvalidMesh("no section could be measured on the mesh".into())
    })?;

    let size = source.bounds().size();
    let extent = size[0].max(size[1]).max(size[2]) as f64;
    let cost_at = |h: f64| cost(&survey, size, h, req.physics, req.modal_modes);
    let max_grid = req.max_grid_voxels.map_or(f64::INFINITY, |n| n as f64);
    let fits = |h: f64, share: f64| {
        let c = cost_at(h);
        c.bytes <= share * budget_bytes as f64 && c.grid <= max_grid
    };
    let at_most = |voxels: f64| smallest(extent * 1e-5, extent, |h| cost_at(h).active <= voxels);
    let floor = tidy(
        smallest(extent * 1e-5, extent, |h| fits(h, MEMORY_HEADROOM)),
        true,
    );

    let radius = req
        .concave_radii
        .iter()
        .min_by(|a, b| a.radius_m.total_cmp(&b.radius_m));
    let (h, limited_by) = if let Some(h) = req.voxel_size_m {
        (h, VoxelPlanLimit::Requested)
    } else {
        let section = thin.thickness_m / TARGET_VOXELS_ACROSS;
        let mut pick = (section, VoxelPlanLimit::Section);
        if let Some(r) = radius {
            let wanted = (r.radius_m / TARGET_VOXELS_PER_RADIUS).max(at_most(FILLET_VOXEL_BUDGET));
            if wanted < pick.0 {
                pick = (wanted, VoxelPlanLimit::Radius);
            }
        }
        let spare = at_most(SPARE_VOXELS).max(thin.thickness_m / MAX_SPARE_VOXELS_ACROSS);
        if spare < pick.0 {
            pick = (spare, VoxelPlanLimit::SpareCapacity);
        }
        let h = tidy(pick.0, false);
        if h >= floor {
            (h, pick.1)
        } else {
            (floor, VoxelPlanLimit::Capacity)
        }
    };

    let name_of = |id: u16| {
        source
            .feature_regions()
            .iter()
            .find(|r| r.id == id)
            .map_or_else(
                || "untagged_surface".to_string(),
                |r| r.entity_ref.clone().unwrap_or_else(|| r.name.clone()),
            )
    };
    let at_h = |r: &blocks_geometry::RegionSection| SectionAtVoxelSize {
        region: name_of(r.region_id),
        thickness_m: r.thickness_m,
        voxels: r.thickness_m / h,
    };
    // Slack for sections measured on f32 vertices.
    let below = |voxels: f64, target: f64| voxels < target * (1.0 - 1e-3);
    let across = thin.thickness_m / h;
    let c = cost_at(h);
    Ok(VoxelPlan {
        voxel_size_m: h,
        verdict: if below(across, MIN_VOXELS_ACROSS) {
            VoxelPlanVerdict::Unresolved
        } else if below(across, TARGET_VOXELS_ACROSS) {
            VoxelPlanVerdict::Marginal
        } else {
            VoxelPlanVerdict::Resolved
        },
        limited_by,
        target_voxels_across: TARGET_VOXELS_ACROSS,
        thinnest: at_h(thin),
        thin_regions: survey
            .regions
            .iter()
            .take_while(|r| below(r.thickness_m / h, TARGET_VOXELS_ACROSS))
            .take(MAX_THIN_REGIONS)
            .map(at_h)
            .collect(),
        smallest_radius: radius.map(|r| RadiusAtVoxelSize {
            name: r.name.clone(),
            radius_m: r.radius_m,
            voxels: r.radius_m / h,
            resolved: !below(r.radius_m / h, TARGET_VOXELS_PER_RADIUS),
        }),
        min_voxel_size_m: floor,
        fits: fits(h, 1.0),
        estimated_voxels: c.active as u64,
        estimated_memory_bytes: c.bytes as u64,
        memory_budget_bytes: budget_bytes as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blocks_core::FeatureRegion;
    use blocks_geometry::MeshSource;

    const MB: usize = 1024 * 1024;

    /// Boxes joined into one mesh, box `k` being region `k + 1`.
    fn boxes(parts: &[([f32; 3], [f32; 3])]) -> MeshSource {
        let (mut verts, mut tris, mut tags, mut regions) = (vec![], vec![], vec![], vec![]);
        for (k, (lo, hi)) in parts.iter().enumerate() {
            let base = verts.len() as u32;
            for i in 0..8 {
                let pick = |ax: usize| if i >> ax & 1 == 1 { hi[ax] } else { lo[ax] };
                verts.push([pick(0), pick(1), pick(2)]);
            }
            for [a, b, c, d] in [
                [0u32, 2, 3, 1],
                [4, 5, 7, 6],
                [0, 1, 5, 4],
                [2, 6, 7, 3],
                [0, 4, 6, 2],
                [1, 3, 7, 5],
            ] {
                tris.push([base + a, base + b, base + c]);
                tris.push([base + a, base + c, base + d]);
                tags.extend([k as u16 + 1; 2]);
            }
            regions.push(FeatureRegion {
                id: k as u16 + 1,
                name: format!("part_{k}"),
                entity_ref: None,
            });
        }
        MeshSource::from_indexed(&verts, &tris, Some(&tags), regions).unwrap()
    }

    fn request() -> VoxelPlanRequest {
        VoxelPlanRequest {
            source: GeometrySourceSpec::Box {
                min_m: [0.0; 3],
                max_m: [1.0; 3],
            },
            physics: Physics::SolidMechanics,
            modal_modes: 0,
            voxel_size_m: None,
            concave_radii: vec![],
            max_grid_voxels: None,
        }
    }

    fn radius(mm: f64) -> Vec<NamedRadius> {
        vec![NamedRadius {
            name: "b1:F07".into(),
            radius_m: mm * 1e-3,
        }]
    }

    #[test]
    fn survey_measures_a_plate_and_finds_a_small_rib() {
        let s = MeshSource::unit_box_tagged([0.0; 3], [0.1, 0.06, 0.005])
            .section_survey()
            .unwrap();
        assert!((s.volume_m3 / 3.0e-5 - 1.0).abs() < 1e-4);
        assert!((s.area_m2 / 0.0136 - 1.0).abs() < 1e-4);
        assert_eq!(s.regions.len(), 6);
        assert!((s.regions[0].thickness_m - 0.005).abs() < 1e-7);
        assert!((s.regions[5].thickness_m - 0.1).abs() < 1e-7);

        // The rib is 0.2 % of the surface; a percentile over the whole part would miss it.
        let part = boxes(&[
            ([0.0; 3], [0.3, 0.3, 0.1]),
            ([0.1, 0.1, 0.1], [0.120, 0.101, 0.115]),
        ]);
        let s = part.section_survey().unwrap();
        assert_eq!(s.regions[0].region_id, 2);
        assert!((s.regions[0].thickness_m - 0.001).abs() < 1e-6);
    }

    #[test]
    fn the_thinnest_section_sets_the_size() {
        let part = boxes(&[([0.0; 3], [0.4, 0.3, 0.008])]);
        let p = plan_voxel_size(&part, &request(), 1024 * MB).unwrap();
        assert_eq!(p.limited_by, VoxelPlanLimit::Section);
        assert_eq!(p.verdict, VoxelPlanVerdict::Resolved);
        assert!((p.voxel_size_m - 0.001).abs() < 1e-8, "{p:?}");
        assert!(p.fits && p.thin_regions.is_empty());
        assert!(p.min_voxel_size_m < p.voxel_size_m);
    }

    #[test]
    fn a_small_part_gets_spare_voxels_up_to_a_cap() {
        let part = boxes(&[([0.0; 3], [0.02, 0.02, 0.008])]);
        let p = plan_voxel_size(&part, &request(), 1024 * MB).unwrap();
        assert_eq!(p.limited_by, VoxelPlanLimit::SpareCapacity);
        assert!((p.thinnest.voxels - 16.0).abs() < 0.1, "{p:?}");
    }

    #[test]
    fn a_radius_refines_the_grid_only_within_its_budget() {
        let part = boxes(&[([0.0; 3], [0.08, 0.06, 0.03])]);
        let mut req = request();
        req.concave_radii = radius(2.4);
        let p = plan_voxel_size(&part, &req, 1024 * MB).unwrap();
        assert!(p.smallest_radius.as_ref().unwrap().resolved, "{p:?}");

        req.concave_radii = radius(0.2);
        let p = plan_voxel_size(&part, &req, 1024 * MB).unwrap();
        assert_eq!(p.limited_by, VoxelPlanLimit::Radius);
        assert!(!p.smallest_radius.as_ref().unwrap().resolved);
        assert!(p.estimated_voxels <= 410_000, "{p:?}");
        assert_eq!(p.verdict, VoxelPlanVerdict::Resolved);
    }

    #[test]
    fn a_thin_rib_on_a_large_part_is_named_when_the_limits_cross() {
        let part = boxes(&[
            ([0.0; 3], [0.3, 0.3, 0.1]),
            ([0.1, 0.1, 0.1], [0.120, 0.101, 0.115]),
        ]);
        let p = plan_voxel_size(&part, &request(), 1024 * MB).unwrap();
        assert_eq!(p.limited_by, VoxelPlanLimit::Capacity);
        assert_eq!(p.verdict, VoxelPlanVerdict::Unresolved);
        assert_eq!(p.voxel_size_m, p.min_voxel_size_m);
        assert_eq!(p.thin_regions.len(), 1);
        assert_eq!(p.thin_regions[0].region, "part_1");
        assert!(p.fits);

        // More memory buys a finer grid; the client's grid cap can take it away again.
        let mut req = request();
        let more = plan_voxel_size(&part, &req, 8192 * MB).unwrap();
        assert!(more.voxel_size_m < 0.6 * p.voxel_size_m);
        req.max_grid_voxels = Some(1_000_000);
        let capped = plan_voxel_size(&part, &req, 8192 * MB).unwrap();
        assert!(capped.voxel_size_m > p.voxel_size_m);
    }

    #[test]
    fn a_requested_size_is_assessed_not_replaced() {
        let part = boxes(&[([0.0; 3], [0.1, 0.05, 0.006])]);
        let mut req = request();
        for (h, verdict) in [
            (0.75e-3, VoxelPlanVerdict::Resolved),
            (1e-3, VoxelPlanVerdict::Marginal),
            (2e-3, VoxelPlanVerdict::Unresolved),
        ] {
            req.voxel_size_m = Some(h);
            let p = plan_voxel_size(&part, &req, 1024 * MB).unwrap();
            assert_eq!((p.voxel_size_m, p.verdict), (h, verdict));
            assert_eq!(p.limited_by, VoxelPlanLimit::Requested);
        }
        req.voxel_size_m = Some(2e-5);
        assert!(!plan_voxel_size(&part, &req, 1024 * MB).unwrap().fits);
    }

    #[test]
    fn bad_requests_are_refused() {
        let part = boxes(&[([0.0; 3], [0.1, 0.05, 0.006])]);
        let mut req = request();
        req.voxel_size_m = Some(f64::NAN);
        assert!(plan_voxel_size(&part, &req, MB).is_err());
        let mut req = request();
        req.concave_radii = radius(0.0);
        assert!(plan_voxel_size(&part, &req, MB).is_err());
        let mut req = request();
        req.physics = Physics::FluidFlow;
        assert!(plan_voxel_size(&part, &req, MB).is_err());
        let ball = blocks_geometry::SphereSdf::new([0.0; 3], 0.01);
        assert!(plan_voxel_size(&ball, &request(), MB).is_err());
    }

    #[test]
    fn the_cost_estimate_matches_the_grid_that_is_built() {
        for (size, h) in [([0.06, 0.04, 0.02], 1e-3f32), ([0.1, 0.08, 0.004], 0.5e-3)] {
            let part = boxes(&[([0.0; 3], size)]);
            let grid = blocks_grid::BrickGrid::build(&part, h, blocks_grid::DomainMode::SolidOnly)
                .unwrap();
            let survey = part.section_survey().unwrap();
            let c = cost(&survey, size, h as f64, Physics::SolidMechanics, 0);
            let voxels = (grid.stats.interior_solid_voxels + grid.stats.cut_boundary_voxels) as f64;
            assert!(
                (c.active / voxels - 1.0).abs() < 0.2,
                "{} vs {voxels}",
                c.active
            );
            let slots = grid.total_voxel_slots();
            let real = (slots * SOLID_SLOT_BYTES + solid_bytes(slots, voxels as usize, 0)) as f64;
            assert!((c.bytes / real - 1.0).abs() < 0.3, "{} vs {real}", c.bytes);
        }
    }
}
