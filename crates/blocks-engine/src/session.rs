//! Core `Session` orchestrating GPU context, model/grid caching, warm-starts,
//! cancellation, probing, comparison, and Puzzle ADR 0101 handoffs.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use blocks_cht::{ChtProblem, ChtResult, ChtSolver, ChtThermalBc};
use blocks_core::{
    Aabb, BackendPreference, BlocksError, FeatureRegion, FeatureType, Hotspot, Physics, Result,
    StudySpec,
};
use blocks_fluid::{
    DomainFace, FluidBc, FluidProblem, FluidResult, LbmConfig, LbmSolver, solve_sequenced,
};
use blocks_geometry::{
    CylinderSdf, FeatureSdf, FidgetSource, GeometrySource, MeshSource, SphereSdf,
};
use blocks_gpu::{ComputeBackend, WgpuBackend};
use blocks_grid::{
    BRICK_DIM, BRICK_VOL, BrickGrid, DomainMode, EMPTY_BRICK, unpack_region_id,
};
use blocks_puzzle::{
    DesignParameter, EstimateScalars, ExportOptions, ExportedPackage, PartKind, VtiField,
    export_puzzle_handoff, load_design_package_mesh, sprint_mesh_to_geometry,
};
use blocks_solid::{
    AgfemStructuralSolver, LocalPatchRefiner, ModalResult, StructuralProblem, StructuralResult,
    StructuralSolver, modal::ModalSolver,
};
use blocks_thermal::{SbmThermalSolver, ThermalProblem, ThermalResult, ThermalSolver};

use crate::types::{
    CompareDelta, CompareReport, FieldBuffer, GeometrySourceSpec, LoadGeometryRequest,
    ModelSummary, ProbePointResult, ProbeQuery, ProbeRegionResult, ProbeResponse, SolveOptions,
    SolveSummary, StudySummary,
};

struct ModelRecord {
    name: String,
    source: Arc<dyn GeometrySource>,
    source_path: Option<PathBuf>,
    part_kind: PartKind,
    parameters: Vec<DesignParameter>,
    /// Cached BrickGrid keyed by `(voxel_size_bits, domain_mode_key)` for instant warm re-solves.
    cached_grid: Option<(u32, u64, Arc<BrickGrid>)>,
}

enum CachedSolveField {
    Solid {
        result: StructuralResult,
        _modal: Option<ModalResult>,
        /// Per-active-voxel von Mises stress [Pa] (same indexing as `BrickGrid`).
        voxel_vm_pa: Vec<f32>,
    },
    Thermal {
        result: ThermalResult,
    },
    Fluid {
        result: FluidResult,
    },
    Cht {
        result: ChtResult,
    },
}

struct StudyRecord {
    model_id: String,
    spec: StudySpec,
    fluid_domain: Option<Aabb>,
    last_grid: Option<Arc<BrickGrid>>,
    last_summary: Option<SolveSummary>,
    last_field: Option<CachedSolveField>,
}

/// Long-lived in-process or daemon analysis session holding persistent GPU state,
/// geometry/grid caches, and warm-start solution buffers.
pub struct Session {
    gpu: Option<Arc<WgpuBackend>>,
    models: HashMap<String, ModelRecord>,
    studies: HashMap<String, StudyRecord>,
    memory_budget_bytes: usize,
    next_id: AtomicU64,
}

impl Session {
    /// Create a new `Session` with a VRAM/RAM memory budget (default recommendation: 1–2 GiB).
    /// Automatically initializes the `wgpu` Metal/Vulkan/DX12 backend when available.
    pub fn new(memory_budget_bytes: usize) -> Self {
        let gpu = WgpuBackend::new().ok().map(Arc::new);
        Self {
            gpu,
            models: HashMap::new(),
            studies: HashMap::new(),
            memory_budget_bytes: memory_budget_bytes.max(64 * 1024 * 1024),
            next_id: AtomicU64::new(1),
        }
    }

    /// Create a deterministic CPU-only `Session` (useful for GPU-less CI or unit tests).
    pub fn new_cpu_only(memory_budget_bytes: usize) -> Self {
        Self {
            gpu: None,
            models: HashMap::new(),
            studies: HashMap::new(),
            memory_budget_bytes: memory_budget_bytes.max(64 * 1024 * 1024),
            next_id: AtomicU64::new(1),
        }
    }

    pub fn backend_name(&self) -> String {
        self.gpu
            .as_ref()
            .map(|g| g.name().to_string())
            .unwrap_or_else(|| "cpu (rayon)".into())
    }

    pub fn memory_budget_bytes(&self) -> usize {
        self.memory_budget_bytes
    }

    fn alloc_id(&self, prefix: &str) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{n}")
    }

    /// Register an arbitrary in-process `GeometrySource` (for zero-copy Rust embedding in Clay).
    pub fn register_geometry_source(
        &mut self,
        name: impl Into<String>,
        source: Arc<dyn GeometrySource>,
        source_path: Option<PathBuf>,
        part_kind: PartKind,
        target_voxels: Option<usize>,
    ) -> ModelSummary {
        let model_id = self.alloc_id("model");
        let name = name.into();
        let summary = build_model_summary(&model_id, &name, source.as_ref(), target_voxels);
        self.models.insert(
            model_id,
            ModelRecord {
                name,
                source,
                source_path,
                part_kind,
                parameters: Vec::new(),
                cached_grid: None,
            },
        );
        summary
    }

    /// Load geometry from a declarative `LoadGeometryRequest` (Rhai, STL, 3MF, Sprint mesh,
    /// Puzzle ADR 0101 package, or primitive).
    pub fn load_geometry(&mut self, req: LoadGeometryRequest) -> Result<ModelSummary> {
        let (source, source_path, part_kind, parameters) = build_geometry_source(&req.source)?;
        let model_id = self.alloc_id("model");
        let summary = build_model_summary(&model_id, &req.name, source.as_ref(), req.target_voxels);
        self.models.insert(
            model_id,
            ModelRecord {
                name: req.name,
                source,
                source_path,
                part_kind,
                parameters,
                cached_grid: None,
            },
        );
        Ok(summary)
    }

    /// Update an existing model's geometry in place (preserving model ID and warm-start caches on
    /// studies that reference it).
    pub fn update_geometry(
        &mut self,
        model_id: &str,
        source_spec: &GeometrySourceSpec,
        target_voxels: Option<usize>,
    ) -> Result<ModelSummary> {
        let (source, source_path, part_kind, parameters) = build_geometry_source(source_spec)?;
        let rec = self.models.get_mut(model_id).ok_or_else(|| {
            BlocksError::InvalidParameter(format!("unknown model_id '{model_id}'"))
        })?;
        rec.source = source;
        rec.source_path = source_path;
        rec.part_kind = part_kind;
        rec.parameters = parameters;
        rec.cached_grid = None;
        Ok(build_model_summary(
            model_id,
            &rec.name,
            rec.source.as_ref(),
            target_voxels,
        ))
    }

    /// Configure a new physics study attached to an existing `model_id`.
    pub fn configure_study(
        &mut self,
        model_id: &str,
        spec: StudySpec,
        fluid_domain: Option<Aabb>,
    ) -> Result<StudySummary> {
        if !self.models.contains_key(model_id) {
            return Err(BlocksError::InvalidParameter(format!(
                "unknown model_id '{model_id}'"
            )));
        }
        spec.validate()?;
        let study_id = self.alloc_id("study");
        let summary = StudySummary {
            study_id: study_id.clone(),
            model_id: model_id.into(),
            name: spec.name.clone(),
            physics: spec.physics,
            feature_count: spec.features.len(),
        };
        self.studies.insert(
            study_id,
            StudyRecord {
                model_id: model_id.into(),
                spec,
                fluid_domain,
                last_grid: None,
                last_summary: None,
                last_field: None,
            },
        );
        Ok(summary)
    }

    /// Run (or warm-start re-solve) a configured study with optional cooperative cancellation.
    pub fn solve(
        &mut self,
        study_id: &str,
        opts: SolveOptions,
        cancel: Option<&AtomicBool>,
    ) -> Result<SolveSummary> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(BlocksError::SolverFailure("solve cancelled before start".into()));
        }

        let (model_id, spec, fluid_domain) = {
            let st = self.studies.get(study_id).ok_or_else(|| {
                BlocksError::InvalidParameter(format!("unknown study_id '{study_id}'"))
            })?;
            (st.model_id.clone(), st.spec.clone(), st.fluid_domain)
        };

        let source = {
            let mr = self.models.get(&model_id).ok_or_else(|| {
                BlocksError::InvalidParameter(format!("unknown model_id '{model_id}'"))
            })?;
            Arc::clone(&mr.source)
        };

        let h = opts
            .voxel_size_m
            .or(spec.settings.voxel_size_m)
            .unwrap_or_else(|| {
                recommend_voxel_size(source.bounds(), spec.settings.target_active_voxels)
            });

        let domain_mode = match spec.physics {
            Physics::SolidMechanics | Physics::HeatTransfer => DomainMode::SolidOnly,
            Physics::FluidFlow | Physics::ConjugateHeatTransfer => {
                let dom = fluid_domain.unwrap_or_else(|| {
                    let b = source.bounds();
                    let s = b.size();
                    let pad = s[0].max(s[1]).max(s[2]).max(4.0 * h);
                    Aabb::new(
                        [b.min[0] - 0.5 * pad, b.min[1] - 0.5 * pad, b.min[2] - 0.5 * pad],
                        [b.max[0] + 1.5 * pad, b.max[1] + 0.5 * pad, b.max[2] + 0.5 * pad],
                    )
                });
                DomainMode::SolidAndFluid { domain_bounds: dom }
            }
        };

        // Guard against runaway memory allocations beyond session memory_budget_bytes.
        let est_box = match domain_mode {
            DomainMode::SolidOnly => source.bounds(),
            DomainMode::SolidAndFluid { domain_bounds } => domain_bounds,
        };
        let s = est_box.size();
        let est_voxels = ((s[0] / h).ceil().max(1.0)
            * (s[1] / h).ceil().max(1.0)
            * (s[2] / h).ceil().max(1.0)) as usize;
        let bytes_per_vox = match spec.physics {
            Physics::FluidFlow | Physics::ConjugateHeatTransfer => 120,
            Physics::SolidMechanics => 64,
            Physics::HeatTransfer => 32,
        };
        if est_voxels.saturating_mul(bytes_per_vox) > self.memory_budget_bytes * 4 {
            return Err(BlocksError::InvalidParameter(format!(
                "requested voxel_size_m={h:.5} (~{est_voxels} bounding voxels) exceeds session memory budget ({} MB)",
                self.memory_budget_bytes / (1024 * 1024)
            )));
        }

        // Reuse cached BrickGrid if geometry + spacing + domain match.
        let mode_key = domain_mode_key(&domain_mode);
        let grid = {
            let mr = self.models.get_mut(&model_id).unwrap();
            if let Some((h_bits, mk, ref g)) = mr.cached_grid
                && h_bits == h.to_bits()
                && mk == mode_key
                && g.geometry_hash == source.content_hash()
            {
                Arc::clone(g)
            } else {
                let built = Arc::new(BrickGrid::build(source.as_ref(), h, domain_mode)?);
                mr.cached_grid = Some((h.to_bits(), mode_key, Arc::clone(&built)));
                built
            }
        };

        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(BlocksError::SolverFailure("solve cancelled after grid build".into()));
        }

        let gpu_ref: Option<&WgpuBackend> = match spec.settings.backend {
            BackendPreference::Cpu => None,
            BackendPreference::Gpu => Some(self.gpu.as_deref().ok_or_else(|| {
                BlocksError::GpuUnavailable("GPU requested but no wgpu adapter initialized".into())
            })?),
            BackendPreference::Auto => self.gpu.as_deref(),
        };
        let backend_used = gpu_ref
            .map(|g| g.name().to_string())
            .unwrap_or_else(|| "cpu (rayon)".into());

        // Compute solid mass [kg] when solid material is present.
        let solid_mass_kg = spec.solid_material.as_ref().map(|m| {
            let h3 = (grid.voxel_size as f64).powi(3);
            let vol_m3: f64 = grid.vol_frac.iter().map(|&v| v as f64 * h3).sum();
            vol_m3 * m.density_kg_m3
        });

        let st = self.studies.get_mut(study_id).unwrap();
        let (estimates, hotspots, confidence, warm_started, cached_field) = match spec.physics {
            Physics::SolidMechanics => {
                let mat = spec.solid_material.as_ref().unwrap();
                let mut prob = StructuralProblem::from_features(&grid, mat, &spec.features)?;
                prob.relative_tolerance = spec.settings.relative_tolerance;
                prob.max_iterations = spec.settings.max_iterations;

                let warm_guess = if spec.settings.warm_start {
                    match &st.last_field {
                        Some(CachedSolveField::Solid { result, .. }) => {
                            Some(result.nodal_displacement_m.as_slice())
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let warm_started = warm_guess.is_some();

                // Note: for slender/high-condition-number structural problems, StructuralSolver
                // uses exact f64 outer PCG on CPU (Metal f32 operator has fast-math limits on 20:1 beams).
                let struct_gpu = match spec.settings.backend {
                    BackendPreference::Gpu => gpu_ref,
                    _ => None,
                };
                let mut res = if opts.enable_agfem || opts.enable_sbm {
                    let sbm_src = opts.enable_sbm.then_some(source.as_ref());
                    let sbm_passes = if opts.enable_sbm { 2 } else { 0 };
                    let (r, _ag_stats) =
                        AgfemStructuralSolver::solve(&grid, &prob, sbm_src, sbm_passes)?;
                    r
                } else {
                    StructuralSolver::solve(&grid, &prob, warm_guess, struct_gpu)?
                };

                // Optional V2 (M5) 2-level `h -> h/2` Local Patch Refinement on top-N hotspots!
                if opts.refine_hotspots > 0 && !res.hotspots.is_empty() {
                    let count = opts.refine_hotspots.min(res.hotspots.len());
                    let mut refined_peak = res.peak_von_mises_pa;
                    let mut max_delta_pct = 0.0f32;
                    for hi in 0..count {
                        if let Ok(patch) = LocalPatchRefiner::refine_hotspot(
                            &grid,
                            source.as_ref(),
                            &prob,
                            &res,
                            hi,
                            6.0,
                            struct_gpu,
                        ) {
                            refined_peak = refined_peak.max(patch.fine_peak_vm_pa);
                            max_delta_pct = max_delta_pct.max(patch.stress_delta_pct);
                            res.hotspots[hi] = patch.refined_hotspot;
                            res.solve_time_ms += patch.solve_time_ms;
                        }
                    }
                    res.peak_von_mises_pa = refined_peak;
                    res.min_safety_factor = prob
                        .yield_strength_pa
                        .filter(|_| refined_peak > 1.0)
                        .map(|y| y / refined_peak);
                    res.confidence.estimated_uncertainty.peak_gradient_pct = Some(max_delta_pct);
                    res.confidence.estimated_uncertainty.method =
                        "v2_local_patch_refinement_h_over_2".into();
                }

                let modal = if opts.modal_modes > 0 {
                    Some(ModalSolver::solve(&grid, &prob, opts.modal_modes, None)?)
                } else {
                    None
                };

                // Scatter element von Mises stresses onto BrickGrid voxel slots for probing & .vti.
                let mut voxel_vm_pa = vec![0.0f32; grid.total_voxel_slots()];
                for es in &res.element_stresses {
                    if es.voxel_idx < voxel_vm_pa.len() {
                        voxel_vm_pa[es.voxel_idx] = es.von_mises_pa as f32;
                    }
                }

                let estimates = EstimateScalars {
                    max_displacement_m: Some(res.max_displacement_m),
                    peak_von_mises_pa: Some(res.peak_von_mises_pa),
                    min_safety_factor: res.min_safety_factor,
                    mass_kg: solid_mass_kg,
                    modal_frequencies_hz: modal
                        .as_ref()
                        .map(|m| m.modes.iter().map(|md| md.frequency_hz).collect())
                        .unwrap_or_default(),
                    solve_time_ms: Some(res.solve_time_ms),
                    ..Default::default()
                };
                let hotspots = res.hotspots.clone();
                let confidence = res.confidence.clone();
                (
                    estimates,
                    hotspots,
                    confidence,
                    warm_started,
                    CachedSolveField::Solid {
                        result: res,
                        _modal: modal,
                        voxel_vm_pa,
                    },
                )
            }
            Physics::HeatTransfer => {
                let mat = spec.solid_material.as_ref().unwrap();
                let mut prob = ThermalProblem::from_features(&grid, mat, &spec.features)?;
                prob.relative_tolerance = spec.settings.relative_tolerance.min(1e-4);
                prob.max_iterations = spec.settings.max_iterations;

                let warm_guess = if spec.settings.warm_start {
                    match &st.last_field {
                        Some(CachedSolveField::Thermal { result })
                            if result.temperature_k.len() == grid.total_voxel_slots() =>
                        {
                            Some(result.temperature_k.as_slice())
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let warm_started = warm_guess.is_some();

                let res = if opts.enable_sbm {
                    SbmThermalSolver::solve(&grid, &prob, 4, gpu_ref)?
                } else {
                    ThermalSolver::solve(&grid, &prob, warm_guess, None, gpu_ref)?
                };
                let hotspots = extract_thermal_hotspots(&grid, &res.temperature_k, 5);
                let estimates = EstimateScalars {
                    mass_kg: solid_mass_kg,
                    min_temperature_k: Some(res.min_temp_k),
                    max_temperature_k: Some(res.max_temp_k),
                    total_heat_flow_w: Some(res.convective_heat_loss_w.max(res.dirichlet_heat_in_w.abs())),
                    solve_time_ms: Some(res.solve_time_ms),
                    ..Default::default()
                };
                let confidence = res.confidence.clone();
                (
                    estimates,
                    hotspots,
                    confidence,
                    warm_started,
                    CachedSolveField::Thermal { result: res },
                )
            }
            Physics::FluidFlow => {
                let mat = spec.fluid_material.as_ref().unwrap();
                let mut prob = fluid_problem_from_features(mat, &spec.features, h as f64)?;
                if let Some(steps) = opts.fluid_max_steps {
                    prob.config.max_steps = steps;
                }

                let warm_pops = if spec.settings.warm_start && !opts.fluid_sequenced {
                    match &st.last_field {
                        Some(CachedSolveField::Fluid { result })
                            if result.populations.len() == grid.total_voxel_slots() * 19 =>
                        {
                            Some(result.populations.as_slice())
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let warm_started = warm_pops.is_some();

                let (grid_used, res) = if opts.fluid_sequenced && !warm_started {
                    let dom = match domain_mode {
                        DomainMode::SolidAndFluid { domain_bounds } => domain_bounds,
                        DomainMode::SolidOnly => source.bounds(),
                    };
                    let coarse_steps = (prob.config.max_steps / 3).max(200);
                    let (seq_grid, seq_res) = solve_sequenced(
                        dom,
                        h,
                        source.as_ref(),
                        &prob,
                        coarse_steps,
                        gpu_ref,
                        cancel,
                        &mut |_: &blocks_fluid::FluidFrame| {},
                    )?;
                    (Arc::new(seq_grid), seq_res)
                } else {
                    let res = LbmSolver::solve_streaming(
                        &grid,
                        source.as_ref(),
                        &prob,
                        warm_pops,
                        gpu_ref,
                        cancel,
                        &mut |_: &blocks_fluid::FluidFrame| {},
                    )?;
                    (Arc::clone(&grid), res)
                };

                let drag_mag = (res.drag_force_n[0].powi(2)
                    + res.drag_force_n[1].powi(2)
                    + res.drag_force_n[2].powi(2))
                .sqrt();
                let pressure_drop = estimate_pressure_drop(&grid_used, &res);
                let hotspots = extract_fluid_hotspots(&grid_used, &res, 5);
                let estimates = EstimateScalars {
                    pressure_drop_pa: Some(pressure_drop),
                    drag_force_n: Some(drag_mag),
                    max_velocity_m_s: Some(res.max_velocity_m_s),
                    max_mach: Some(res.max_mach),
                    solve_time_ms: Some(res.solve_time_ms),
                    ..Default::default()
                };
                let confidence = res.confidence.clone();
                (
                    estimates,
                    hotspots,
                    confidence,
                    warm_started,
                    CachedSolveField::Fluid { result: res },
                )
            }
            Physics::ConjugateHeatTransfer => {
                let solid_mat = spec.solid_material.as_ref().unwrap();
                let fluid_mat = spec.fluid_material.as_ref().unwrap();
                let mut cht_prob =
                    cht_problem_from_features(&grid, solid_mat, fluid_mat, &spec.features, h as f64)?;
                if let Some(steps) = opts.fluid_max_steps {
                    cht_prob.fluid.config.max_steps = steps;
                }
                cht_prob.fluid_sequenced = opts.fluid_sequenced;

                let warm_pops = if spec.settings.warm_start && !opts.fluid_sequenced {
                    match &st.last_field {
                        Some(CachedSolveField::Cht { result })
                            if result.fluid.populations.len() == grid.total_voxel_slots() * 19 =>
                        {
                            Some(result.fluid.populations.as_slice())
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let warm_started = warm_pops.is_some();

                let res = ChtSolver::solve(
                    &grid,
                    source.as_ref(),
                    &cht_prob,
                    warm_pops,
                    gpu_ref,
                    cancel,
                )?;
                let hotspots = extract_thermal_hotspots(&grid, &res.temperature_k, 5);
                let drag_mag = (res.fluid.drag_force_n[0].powi(2)
                    + res.fluid.drag_force_n[1].powi(2)
                    + res.fluid.drag_force_n[2].powi(2))
                .sqrt();
                let estimates = EstimateScalars {
                    mass_kg: solid_mass_kg,
                    min_temperature_k: Some(res.solid_min_temp_k),
                    max_temperature_k: Some(res.solid_max_temp_k),
                    total_heat_flow_w: Some(res.total_heat_in_w),
                    pressure_drop_pa: Some(res.pressure_drop_pa),
                    drag_force_n: Some(drag_mag),
                    max_velocity_m_s: Some(res.fluid.max_velocity_m_s),
                    max_mach: Some(res.fluid.max_mach),
                    solve_time_ms: Some(res.total_time_ms),
                    ..Default::default()
                };
                let confidence = res.confidence.clone();
                (
                    estimates,
                    hotspots,
                    confidence,
                    warm_started,
                    CachedSolveField::Cht { result: res },
                )
            }
        };

        let summary = SolveSummary {
            study_id: study_id.into(),
            model_id,
            physics: spec.physics,
            backend_used,
            warm_started,
            voxel_size_m: grid.voxel_size,
            active_bricks: grid.stats.active_bricks,
            active_voxels: grid.stats.interior_solid_voxels
                + grid.stats.cut_boundary_voxels
                + grid.stats.interior_fluid_voxels,
            estimates,
            hotspots,
            confidence,
        };
        st.last_grid = Some(grid);
        st.last_summary = Some(summary.clone());
        st.last_field = Some(cached_field);
        Ok(summary)
    }

    /// Query solved fields at arbitrary world-space coordinates, named regions, or top-K hotspots.
    pub fn probe(&self, study_id: &str, query: ProbeQuery) -> Result<ProbeResponse> {
        let st = self.studies.get(study_id).ok_or_else(|| {
            BlocksError::InvalidParameter(format!("unknown study_id '{study_id}'"))
        })?;
        let grid = st.last_grid.as_ref().ok_or_else(|| {
            BlocksError::SolverFailure(format!("study '{study_id}' has not been solved yet"))
        })?;
        let field = st.last_field.as_ref().unwrap();
        let summary = st.last_summary.as_ref().unwrap();

        let mut points = Vec::with_capacity(query.points_m.len());
        for &p in &query.points_m {
            let vidx = locate_voxel(grid, p);
            let (sdf_m, inside_solid) = match vidx {
                Some(i) => (grid.phi[i], grid.vol_frac[i] >= 0.5),
                None => (10.0 * grid.voxel_size, false),
            };
            let mut pr = ProbePointResult {
                position_m: p,
                inside_solid,
                sdf_m,
                displacement_m: None,
                von_mises_pa: None,
                safety_factor: None,
                temperature_k: None,
                velocity_m_s: None,
                pressure_pa: None,
            };
            match field {
                CachedSolveField::Solid {
                    result,
                    voxel_vm_pa,
                    ..
                } => {
                    if let Some(i) = vidx {
                        let vm = voxel_vm_pa[i] as f64;
                        pr.von_mises_pa = Some(vm);
                        if let Some(yield_pa) =
                            st.spec.solid_material.as_ref().and_then(|m| m.yield_strength_pa)
                            && vm > 1.0
                        {
                            pr.safety_factor = Some(yield_pa / vm);
                        }
                    }
                    if let Some(u) = nearest_nodal_displacement(grid, result, p) {
                        pr.displacement_m = Some(u);
                    }
                }
                CachedSolveField::Thermal { result } => {
                    if let Some(i) = vidx {
                        pr.temperature_k = Some(result.temperature_k[i] as f64);
                    }
                }
                CachedSolveField::Fluid { result } => {
                    if let Some(i) = vidx {
                        pr.velocity_m_s = Some(result.velocity_m_s[i]);
                        pr.pressure_pa = Some(result.pressure_pa[i] as f64);
                    }
                }
                CachedSolveField::Cht { result } => {
                    if let Some(i) = vidx {
                        pr.temperature_k = Some(result.temperature_k[i] as f64);
                        pr.velocity_m_s = Some(result.fluid.velocity_m_s[i]);
                        pr.pressure_pa = Some(result.fluid.pressure_pa[i] as f64);
                    }
                }
            }
            points.push(pr);
        }

        let mut regions = Vec::with_capacity(query.regions.len());
        for rname in &query.regions {
            let reg = grid
                .regions
                .iter()
                .find(|r| r.name == *rname || r.entity_ref.as_deref() == Some(rname.as_str()));
            if let Some(reg) = reg {
                let mut count = 0usize;
                let mut max_vm = 0.0f64;
                let mut t_sum = 0.0f64;
                let mut t_max = f64::NEG_INFINITY;
                for i in 0..grid.total_voxel_slots() {
                    if unpack_region_id(grid.flags_region[i]) != reg.id {
                        continue;
                    }
                    count += 1;
                    match field {
                        CachedSolveField::Solid { voxel_vm_pa, .. } => {
                            max_vm = max_vm.max(voxel_vm_pa[i] as f64);
                        }
                        CachedSolveField::Thermal { result } => {
                            let t = result.temperature_k[i] as f64;
                            t_sum += t;
                            t_max = t_max.max(t);
                        }
                        CachedSolveField::Fluid { .. } => {}
                        CachedSolveField::Cht { result } => {
                            let t = result.temperature_k[i] as f64;
                            t_sum += t;
                            t_max = t_max.max(t);
                        }
                    }
                }
                let has_temp = matches!(
                    field,
                    CachedSolveField::Thermal { .. } | CachedSolveField::Cht { .. }
                );
                regions.push(ProbeRegionResult {
                    region_name: reg.name.clone(),
                    entity_ref: reg.entity_ref.clone(),
                    voxel_count: count,
                    max_von_mises_pa: matches!(field, CachedSolveField::Solid { .. })
                        .then_some(max_vm),
                    avg_temperature_k: (has_temp && count > 0).then(|| t_sum / count as f64),
                    max_temperature_k: (has_temp && count > 0).then_some(t_max),
                });
            }
        }

        let hotspots = if query.top_k_hotspots > 0 {
            summary
                .hotspots
                .iter()
                .take(query.top_k_hotspots)
                .cloned()
                .collect()
        } else {
            summary.hotspots.clone()
        };

        Ok(ProbeResponse {
            study_id: study_id.into(),
            physics: st.spec.physics,
            points,
            regions,
            hotspots,
        })
    }

    /// Compare two solved studies (e.g., design iteration A vs B).
    pub fn compare(&self, study_a: &str, study_b: &str) -> Result<CompareReport> {
        let sa = self
            .studies
            .get(study_a)
            .and_then(|s| s.last_summary.as_ref())
            .ok_or_else(|| {
                BlocksError::InvalidParameter(format!("study '{study_a}' not found or unsolved"))
            })?;
        let sb = self
            .studies
            .get(study_b)
            .and_then(|s| s.last_summary.as_ref())
            .ok_or_else(|| {
                BlocksError::InvalidParameter(format!("study '{study_b}' not found or unsolved"))
            })?;
        if sa.physics != sb.physics {
            return Err(BlocksError::InvalidParameter(format!(
                "cannot compare studies with different physics ({:?} vs {:?})",
                sa.physics, sb.physics
            )));
        }

        let mut deltas = Vec::new();
        let mut push_opt = |metric: &str, unit: &str, a: Option<f64>, b: Option<f64>| {
            if let (Some(va), Some(vb)) = (a, b) {
                let d = vb - va;
                let pct = if va.abs() > 1e-18 { 100.0 * d / va } else { 0.0 };
                deltas.push(CompareDelta {
                    metric: metric.into(),
                    unit: unit.into(),
                    value_a: va,
                    value_b: vb,
                    delta: d,
                    delta_pct: pct,
                });
            }
        };

        let ea = &sa.estimates;
        let eb = &sb.estimates;
        push_opt("mass", "kg", ea.mass_kg, eb.mass_kg);
        push_opt("max_displacement", "m", ea.max_displacement_m, eb.max_displacement_m);
        push_opt("peak_von_mises", "Pa", ea.peak_von_mises_pa, eb.peak_von_mises_pa);
        push_opt("min_safety_factor", "1", ea.min_safety_factor, eb.min_safety_factor);
        push_opt("max_temperature", "K", ea.max_temperature_k, eb.max_temperature_k);
        push_opt("total_heat_flow", "W", ea.total_heat_flow_w, eb.total_heat_flow_w);
        push_opt("pressure_drop", "Pa", ea.pressure_drop_pa, eb.pressure_drop_pa);
        push_opt("drag_force", "N", ea.drag_force_n, eb.drag_force_n);

        let summary = deltas
            .iter()
            .map(|d| format!("{}: {:+.1}%", d.metric, d.delta_pct))
            .collect::<Vec<_>>()
            .join(", ");

        Ok(CompareReport {
            study_a: study_a.into(),
            study_b: study_b.into(),
            physics: sa.physics,
            deltas,
            summary,
        })
    }

    /// Export a solved study as a complete Puzzle ADR 0101 Design Package + `blocks_estimate.json`
    /// + optional `blocks_fields.vti`.
    pub fn export_puzzle(
        &self,
        study_id: &str,
        out_dir: &Path,
        design_name: Option<&str>,
        write_vti: bool,
    ) -> Result<ExportedPackage> {
        let st = self.studies.get(study_id).ok_or_else(|| {
            BlocksError::InvalidParameter(format!("unknown study_id '{study_id}'"))
        })?;
        let mr = self.models.get(&st.model_id).unwrap();
        let grid = st.last_grid.as_ref().ok_or_else(|| {
            BlocksError::SolverFailure(format!("study '{study_id}' has not been solved yet"))
        })?;
        let summary = st.last_summary.as_ref().unwrap();
        let field = st.last_field.as_ref().unwrap();

        let mut extra_vti_fields = Vec::new();
        if write_vti {
            match field {
                CachedSolveField::Solid { voxel_vm_pa, .. } => {
                    extra_vti_fields.push(VtiField {
                        name: "von_mises_pa".into(),
                        role: "von_mises_stress".into(),
                        unit: "Pa".into(),
                        components: 1,
                        values: voxel_vm_pa.clone(),
                        default_value: 0.0,
                    });
                }
                CachedSolveField::Thermal { result } => {
                    extra_vti_fields.push(VtiField {
                        name: "temperature_k".into(),
                        role: "temperature".into(),
                        unit: "K".into(),
                        components: 1,
                        values: result.temperature_k.clone(),
                        default_value: 293.15,
                    });
                }
                CachedSolveField::Fluid { result } => {
                    let mut vel_flat = Vec::with_capacity(result.velocity_m_s.len() * 3);
                    for v in &result.velocity_m_s {
                        vel_flat.extend_from_slice(v);
                    }
                    extra_vti_fields.push(VtiField {
                        name: "velocity_m_s".into(),
                        role: "velocity".into(),
                        unit: "m/s".into(),
                        components: 3,
                        values: vel_flat,
                        default_value: 0.0,
                    });
                    extra_vti_fields.push(VtiField {
                        name: "pressure_pa".into(),
                        role: "pressure".into(),
                        unit: "Pa".into(),
                        components: 1,
                        values: result.pressure_pa.clone(),
                        default_value: 0.0,
                    });
                }
                CachedSolveField::Cht { result } => {
                    extra_vti_fields.push(VtiField {
                        name: "temperature_k".into(),
                        role: "temperature".into(),
                        unit: "K".into(),
                        components: 1,
                        values: result.temperature_k.clone(),
                        default_value: 293.15,
                    });
                    let mut vel_flat = Vec::with_capacity(result.fluid.velocity_m_s.len() * 3);
                    for v in &result.fluid.velocity_m_s {
                        vel_flat.extend_from_slice(v);
                    }
                    extra_vti_fields.push(VtiField {
                        name: "velocity_m_s".into(),
                        role: "velocity".into(),
                        unit: "m/s".into(),
                        components: 3,
                        values: vel_flat,
                        default_value: 0.0,
                    });
                    extra_vti_fields.push(VtiField {
                        name: "pressure_pa".into(),
                        role: "pressure".into(),
                        unit: "Pa".into(),
                        components: 1,
                        values: result.fluid.pressure_pa.clone(),
                        default_value: 0.0,
                    });
                }
            }
        }

        export_puzzle_handoff(
            out_dir,
            grid,
            &st.spec,
            summary.estimates.clone(),
            summary.confidence.clone(),
            &summary.hotspots,
            ExportOptions {
                design_name: design_name.unwrap_or(&st.spec.name),
                part_name: &mr.name,
                part_kind: mr.part_kind,
                source_geometry_path: mr.source_path.as_deref(),
                parameters: mr.parameters.clone(),
                write_vti,
                extra_vti_fields,
            },
        )
    }

    /// Extract a dense volumetric `f32` field for `blocksd` `mmap` shared-memory transport or
    /// Sprint's WebGPU viewport overlay.
    pub fn extract_field_f32(&self, study_id: &str, field_name: &str) -> Result<FieldBuffer> {
        let st = self.studies.get(study_id).ok_or_else(|| {
            BlocksError::InvalidParameter(format!("unknown study_id '{study_id}'"))
        })?;
        let grid = st.last_grid.as_ref().ok_or_else(|| {
            BlocksError::SolverFailure(format!("study '{study_id}' has not been solved yet"))
        })?;
        let field = st.last_field.as_ref().unwrap();

        let nx = grid.brick_dims[0] as usize * BRICK_DIM;
        let ny = grid.brick_dims[1] as usize * BRICK_DIM;
        let nz = grid.brick_dims[2] as usize * BRICK_DIM;
        let total = nx * ny * nz;

        let (components, unit, mut data) = match (field, field_name) {
            (CachedSolveField::Solid { voxel_vm_pa, .. }, "von_mises_pa" | "default") => {
                (1usize, "Pa", scatter_scalar(grid, voxel_vm_pa, 0.0, total, nx, ny))
            }
            (CachedSolveField::Thermal { result }, "temperature_k" | "default") => (
                1usize,
                "K",
                scatter_scalar(grid, &result.temperature_k, 0.0, total, nx, ny),
            ),
            (CachedSolveField::Fluid { result }, "velocity_mag_m_s" | "default") => {
                let mag: Vec<f32> = result
                    .velocity_m_s
                    .iter()
                    .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                    .collect();
                (1usize, "m/s", scatter_scalar(grid, &mag, 0.0, total, nx, ny))
            }
            (CachedSolveField::Fluid { result }, "pressure_pa") => (
                1usize,
                "Pa",
                scatter_scalar(grid, &result.pressure_pa, 0.0, total, nx, ny),
            ),
            (CachedSolveField::Cht { result }, "temperature_k" | "default") => (
                1usize,
                "K",
                scatter_scalar(grid, &result.temperature_k, 293.15, total, nx, ny),
            ),
            (CachedSolveField::Cht { result }, "velocity_mag_m_s") => {
                let mag: Vec<f32> = result
                    .fluid
                    .velocity_m_s
                    .iter()
                    .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                    .collect();
                (1usize, "m/s", scatter_scalar(grid, &mag, 0.0, total, nx, ny))
            }
            (CachedSolveField::Cht { result }, "pressure_pa") => (
                1usize,
                "Pa",
                scatter_scalar(grid, &result.fluid.pressure_pa, 0.0, total, nx, ny),
            ),
            (_, "sdf_m") => (
                1usize,
                "m",
                scatter_scalar(grid, &grid.phi, 10.0 * grid.voxel_size, total, nx, ny),
            ),
            _ => {
                return Err(BlocksError::InvalidParameter(format!(
                    "field '{field_name}' not available for study '{study_id}'"
                )));
            }
        };

        // Ensure deterministic length.
        data.resize(total * components, 0.0);
        Ok(FieldBuffer {
            field_name: field_name.into(),
            unit: unit.into(),
            origin_m: grid.origin,
            voxel_size_m: grid.voxel_size,
            dims: [nx as u32, ny as u32, nz as u32],
            components,
            data,
        })
    }
}

fn scatter_scalar(
    grid: &BrickGrid,
    src: &[f32],
    default_val: f32,
    total: usize,
    nx: usize,
    ny: usize,
) -> Vec<f32> {
    let mut out = vec![default_val; total];
    for (b_id, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
        let base = b_id * BRICK_VOL;
        let gx0 = bx as usize * BRICK_DIM;
        let gy0 = by as usize * BRICK_DIM;
        let gz0 = bz as usize * BRICK_DIM;
        for lz in 0..BRICK_DIM {
            let gz = gz0 + lz;
            for ly in 0..BRICK_DIM {
                let gy = gy0 + ly;
                let row = nx * (gy + ny * gz);
                for lx in 0..BRICK_DIM {
                    let s_idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    if s_idx < src.len() {
                        out[gx0 + lx + row] = src[s_idx];
                    }
                }
            }
        }
    }
    out
}

fn build_geometry_source(
    spec: &GeometrySourceSpec,
) -> Result<(Arc<dyn GeometrySource>, Option<PathBuf>, PartKind, Vec<DesignParameter>)> {
    match spec {
        GeometrySourceSpec::Rhai {
            script,
            bounds_min_m,
            bounds_max_m,
            world_to_model_scale,
            features,
        } => {
            let mut src = FidgetSource::from_rhai(
                script,
                Aabb::new(*bounds_min_m, *bounds_max_m),
                *world_to_model_scale,
            )?;
            let engine = fidget::rhai::engine();
            for (idx, f) in features.iter().enumerate() {
                let tree: fidget::context::Tree = engine.eval(&f.script).map_err(|e| {
                    BlocksError::InvalidGeometry(format!(
                        "feature '{}' rhai eval failed: {e}",
                        f.name
                    ))
                })?;
                let region = FeatureRegion {
                    id: (idx + 1) as u16,
                    name: f.name.clone(),
                    entity_ref: f.entity_ref.clone(),
                };
                src = src.with_feature_sdf(FeatureSdf::from_tree(region, tree));
            }
            Ok((Arc::new(src), None, PartKind::Implicit, Vec::new()))
        }
        GeometrySourceSpec::StlFile { path, unit_scale } => {
            let m = MeshSource::from_stl_file(path, *unit_scale)?;
            Ok((Arc::new(m), Some(path.clone()), PartKind::Combined, Vec::new()))
        }
        GeometrySourceSpec::ThreeMfFile { path } => {
            let m = MeshSource::from_3mf_file(path)?;
            Ok((Arc::new(m), Some(path.clone()), PartKind::Combined, Vec::new()))
        }
        GeometrySourceSpec::DesignPackage { dir } => {
            let (dm, _names, mesh) = load_design_package_mesh(dir)?;
            let src_path = dm.parts.first().map(|p| dir.join(&p.geometry_file));
            Ok((Arc::new(mesh), src_path, PartKind::Combined, dm.parameters))
        }
        GeometrySourceSpec::SprintMesh { payload } => {
            let m = sprint_mesh_to_geometry(payload)?;
            Ok((Arc::new(m), None, PartKind::Explicit, Vec::new()))
        }
        GeometrySourceSpec::Box { min_m, max_m } => {
            let m = MeshSource::unit_box_tagged(*min_m, *max_m);
            Ok((Arc::new(m), None, PartKind::Explicit, Vec::new()))
        }
        GeometrySourceSpec::Sphere { center_m, radius_m } => {
            let s = SphereSdf::new(*center_m, *radius_m);
            Ok((Arc::new(s), None, PartKind::Implicit, Vec::new()))
        }
        GeometrySourceSpec::Cylinder {
            center_m,
            radius_m,
            half_height_m,
        } => {
            let c = CylinderSdf::new(
                [center_m[0], center_m[1]],
                *radius_m,
                center_m[2] - *half_height_m,
                center_m[2] + *half_height_m,
            );
            Ok((Arc::new(c), None, PartKind::Implicit, Vec::new()))
        }
    }
}

fn build_model_summary(
    model_id: &str,
    name: &str,
    source: &dyn GeometrySource,
    target_voxels: Option<usize>,
) -> ModelSummary {
    let b = source.bounds();
    let h = recommend_voxel_size(b, target_voxels.unwrap_or(250_000));
    ModelSummary {
        model_id: model_id.into(),
        name: name.into(),
        content_hash: format!("{:016x}", source.content_hash()),
        bounds_min_m: b.min,
        bounds_max_m: b.max,
        recommended_voxel_size_m: h,
        regions: source.feature_regions().to_vec(),
    }
}

fn recommend_voxel_size(bounds: Aabb, target_voxels: usize) -> f32 {
    let s = bounds.size();
    let vol = (s[0].max(1e-6) as f64) * (s[1].max(1e-6) as f64) * (s[2].max(1e-6) as f64);
    let target = (target_voxels.clamp(1_000, 2_000_000)) as f64;
    let h = (vol / target).cbrt() as f32;
    let min_dim = s[0].min(s[1]).min(s[2]).max(1e-5);
    h.min(min_dim * 0.35).max(1e-5)
}

fn domain_mode_key(mode: &DomainMode) -> u64 {
    match mode {
        DomainMode::SolidOnly => 0,
        DomainMode::SolidAndFluid { domain_bounds } => {
            let mut h: u64 = 0xcbf29ce484222325;
            for v in domain_bounds.min.iter().chain(domain_bounds.max.iter()) {
                for b in v.to_bits().to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
            }
            h | 1
        }
    }
}

fn locate_voxel(grid: &BrickGrid, p: [f32; 3]) -> Option<usize> {
    let h = grid.voxel_size;
    let gx = ((p[0] - grid.origin[0]) / h).floor() as isize;
    let gy = ((p[1] - grid.origin[1]) / h).floor() as isize;
    let gz = ((p[2] - grid.origin[2]) / h).floor() as isize;
    if gx < 0 || gy < 0 || gz < 0 {
        return None;
    }
    let (ux, uy, uz) = (gx as usize, gy as usize, gz as usize);
    let (bx, by, bz) = (ux / BRICK_DIM, uy / BRICK_DIM, uz / BRICK_DIM);
    let [nbx, nby, nbz] = [
        grid.brick_dims[0] as usize,
        grid.brick_dims[1] as usize,
        grid.brick_dims[2] as usize,
    ];
    if bx >= nbx || by >= nby || bz >= nbz {
        return None;
    }
    let b_id = grid.coarse_dir[bx + nbx * (by + nby * bz)];
    if b_id == EMPTY_BRICK {
        return None;
    }
    let (lx, ly, lz) = (ux % BRICK_DIM, uy % BRICK_DIM, uz % BRICK_DIM);
    Some(b_id as usize * BRICK_VOL + lx + BRICK_DIM * (ly + BRICK_DIM * lz))
}

fn nearest_nodal_displacement(
    grid: &BrickGrid,
    res: &StructuralResult,
    p: [f32; 3],
) -> Option<[f32; 3]> {
    let h = grid.voxel_size;
    let mut best_d2 = f32::INFINITY;
    let mut best_idx = None;
    for (i, &[nx, ny, nz]) in res.node_grid_coords.iter().enumerate() {
        let px = grid.origin[0] + nx as f32 * h;
        let py = grid.origin[1] + ny as f32 * h;
        let pz = grid.origin[2] + nz as f32 * h;
        let d2 = (px - p[0]).powi(2) + (py - p[1]).powi(2) + (pz - p[2]).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = Some(i);
        }
    }
    best_idx.map(|i| {
        [
            res.nodal_displacement_m[i * 3],
            res.nodal_displacement_m[i * 3 + 1],
            res.nodal_displacement_m[i * 3 + 2],
        ]
    })
}

fn parse_domain_face(name: &str) -> DomainFace {
    match name.to_ascii_lowercase().as_str() {
        "x_min" | "xmin" | "-x" | "inlet" => DomainFace::XMin,
        "x_max" | "xmax" | "+x" | "outlet" => DomainFace::XMax,
        "y_min" | "ymin" | "-y" => DomainFace::YMin,
        "y_max" | "ymax" | "+y" => DomainFace::YMax,
        "z_min" | "zmin" | "-z" => DomainFace::ZMin,
        "z_max" | "zmax" | "+z" => DomainFace::ZMax,
        _ => DomainFace::XMin,
    }
}

fn fluid_problem_from_features(
    material: &blocks_core::Material,
    features: &[blocks_core::Feature],
    dx: f64,
) -> Result<FluidProblem> {
    let mut bcs = Vec::new();
    let mut u_char = 0.1f64;
    let mut body_accel = [0.0f64; 3];

    for f in features {
        match f.feature_type {
            FeatureType::VelocityInlet => {
                let ux = f
                    .values
                    .get("U")
                    .or_else(|| f.values.get("x"))
                    .copied()
                    .unwrap_or(0.1);
                let uy = f.values.get("y").copied().unwrap_or(0.0);
                let uz = f.values.get("z").copied().unwrap_or(0.0);
                u_char = u_char.max((ux * ux + uy * uy + uz * uz).sqrt());
                let face = f
                    .targets
                    .first()
                    .map(|t| parse_domain_face(t))
                    .unwrap_or(DomainFace::XMin);
                bcs.push(FluidBc::VelocityInlet {
                    face,
                    velocity_m_s: [ux as f32, uy as f32, uz as f32],
                });
            }
            FeatureType::PressureOutlet => {
                let p = f.values.get("p").copied().unwrap_or(0.0) as f32;
                let face = f
                    .targets
                    .first()
                    .map(|t| parse_domain_face(t))
                    .unwrap_or(DomainFace::XMax);
                bcs.push(FluidBc::PressureOutlet {
                    face,
                    pressure_pa: p,
                });
            }
            FeatureType::Symmetry => {
                for t in &f.targets {
                    bcs.push(FluidBc::Symmetry {
                        face: parse_domain_face(t),
                    });
                }
            }
            FeatureType::BodyForce => {
                body_accel = [
                    f.values.get("fx").copied().unwrap_or(0.0) / material.density_kg_m3,
                    f.values.get("fy").copied().unwrap_or(0.0) / material.density_kg_m3,
                    f.values.get("fz").copied().unwrap_or(0.0) / material.density_kg_m3,
                ];
            }
            FeatureType::Wall => {}
            other => {
                return Err(BlocksError::UnsupportedFeature {
                    physics: "fluid_flow".into(),
                    feature: format!("{other:?}"),
                });
            }
        }
    }

    let nu_phys = material.kinematic_viscosity_m2_s().unwrap_or(1.5e-5);
    // Subgrid coarse-grid LES floor: keep cell Reynolds number <= 20 so inline coarse LBM stays
    // unconditionally low-Mach & stable at any user-supplied flow speed.
    let nu_eff = nu_phys.max(u_char * dx / 20.0);
    let mut cfg = LbmConfig::for_characteristic_velocity(nu_eff, dx, u_char, 0.10);
    cfg.max_steps = 800;
    cfg.check_interval = 200;
    let mut prob = FluidProblem::new(material, bcs, cfg)?;
    prob.kinematic_viscosity_m2_s = nu_eff;
    prob.body_accel_m_s2 = body_accel;
    Ok(prob)
}

fn cht_problem_from_features(
    grid: &BrickGrid,
    solid_material: &blocks_core::Material,
    fluid_material: &blocks_core::Material,
    features: &[blocks_core::Feature],
    dx: f64,
) -> Result<ChtProblem> {
    let mut fluid_feats = Vec::new();
    let mut thermal_bcs = Vec::new();
    let mut t_ref_k = 293.15f64;

    let mut name_to_id: HashMap<&str, u16> = HashMap::new();
    for r in &grid.regions {
        name_to_id.insert(r.name.as_str(), r.id);
        if let Some(eref) = &r.entity_ref {
            name_to_id.insert(eref.as_str(), r.id);
        }
    }

    for f in features {
        match f.feature_type {
            FeatureType::VelocityInlet => {
                fluid_feats.push(f.clone());
                let face = f
                    .targets
                    .first()
                    .map(|t| parse_domain_face(t))
                    .unwrap_or(DomainFace::XMin);
                if let Some(&t_in) = f.values.get("T") {
                    t_ref_k = t_in;
                    thermal_bcs.push(ChtThermalBc::InletTemperature { face, temp_k: t_in });
                } else {
                    thermal_bcs.push(ChtThermalBc::InletTemperature {
                        face,
                        temp_k: t_ref_k,
                    });
                }
            }
            FeatureType::PressureOutlet => {
                fluid_feats.push(f.clone());
                let face = f
                    .targets
                    .first()
                    .map(|t| parse_domain_face(t))
                    .unwrap_or(DomainFace::XMax);
                thermal_bcs.push(ChtThermalBc::Outlet { face });
            }
            FeatureType::Symmetry | FeatureType::BodyForce | FeatureType::Wall => {
                fluid_feats.push(f.clone());
            }
            FeatureType::Temperature => {
                let temp_k = *f.values.get("T").ok_or_else(|| {
                    BlocksError::InvalidParameter("temperature feature missing 'T'".into())
                })?;
                for t in &f.targets {
                    if let Some(&rid) = name_to_id.get(t.as_str()) {
                        thermal_bcs.push(ChtThermalBc::RegionTemperature {
                            region_id: rid,
                            temp_k,
                        });
                    } else {
                        thermal_bcs.push(ChtThermalBc::SolidFaceTemperature {
                            face: parse_domain_face(t),
                            temp_k,
                        });
                    }
                }
            }
            FeatureType::HeatFlux => {
                if let Some(&power_w) = f.values.get("Q") {
                    for t in &f.targets {
                        thermal_bcs.push(ChtThermalBc::SolidFacePower {
                            face: parse_domain_face(t),
                            power_w,
                        });
                    }
                } else {
                    let q = *f.values.get("q").ok_or_else(|| {
                        BlocksError::InvalidParameter(
                            "heat_flux feature missing 'q' [W/m^2] or 'Q' [W]".into(),
                        )
                    })?;
                    for t in &f.targets {
                        if let Some(&rid) = name_to_id.get(t.as_str()) {
                            thermal_bcs.push(ChtThermalBc::RegionHeatFlux {
                                region_id: rid,
                                q_w_m2: q,
                            });
                        } else {
                            thermal_bcs.push(ChtThermalBc::SolidFaceHeatFlux {
                                face: parse_domain_face(t),
                                q_w_m2: q,
                            });
                        }
                    }
                }
            }
            FeatureType::HeatGeneration => {
                let q = *f.values.get("q").ok_or_else(|| {
                    BlocksError::InvalidParameter("heat_generation feature missing 'q'".into())
                })?;
                thermal_bcs.push(ChtThermalBc::SolidVolumetricHeat { q_w_m3: q });
            }
            other => {
                return Err(BlocksError::UnsupportedFeature {
                    physics: "conjugate_heat_transfer".into(),
                    feature: format!("{other:?}"),
                });
            }
        }
    }

    let fluid_prob = fluid_problem_from_features(fluid_material, &fluid_feats, dx)?;
    ChtProblem::new(solid_material, fluid_material, fluid_prob, t_ref_k, thermal_bcs)
}

fn estimate_pressure_drop(grid: &BrickGrid, res: &FluidResult) -> f64 {
    let mut x_min = f32::INFINITY;
    let mut x_max = f32::NEG_INFINITY;
    for (b_id, &[bx, _, _]) in grid.brick_coords.iter().enumerate() {
        let base = b_id * BRICK_VOL;
        let ox = grid.origin[0] + (bx as usize * BRICK_DIM) as f32 * grid.voxel_size;
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    if res.is_fluid[idx] {
                        let x = ox + (lx as f32 + 0.5) * grid.voxel_size;
                        x_min = x_min.min(x);
                        x_max = x_max.max(x);
                    }
                }
            }
        }
    }
    if !x_min.is_finite() || (x_max - x_min) < 2.0 * grid.voxel_size {
        return 0.0;
    }
    let band = 1.5 * grid.voxel_size;
    let (mut p_in, mut n_in, mut p_out, mut n_out) = (0.0f64, 0usize, 0.0f64, 0usize);
    for (b_id, &[bx, _, _]) in grid.brick_coords.iter().enumerate() {
        let base = b_id * BRICK_VOL;
        let ox = grid.origin[0] + (bx as usize * BRICK_DIM) as f32 * grid.voxel_size;
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    if !res.is_fluid[idx] {
                        continue;
                    }
                    let x = ox + (lx as f32 + 0.5) * grid.voxel_size;
                    if x <= x_min + band {
                        p_in += res.pressure_pa[idx] as f64;
                        n_in += 1;
                    } else if x >= x_max - band {
                        p_out += res.pressure_pa[idx] as f64;
                        n_out += 1;
                    }
                }
            }
        }
    }
    if n_in > 0 && n_out > 0 {
        (p_in / n_in as f64) - (p_out / n_out as f64)
    } else {
        0.0
    }
}

fn extract_thermal_hotspots(grid: &BrickGrid, temp_k: &[f32], top_k: usize) -> Vec<Hotspot> {
    extract_scalar_hotspots(grid, temp_k, "temperature_k", top_k, |i| grid.vol_frac[i] >= 0.5)
}

fn extract_fluid_hotspots(grid: &BrickGrid, res: &FluidResult, top_k: usize) -> Vec<Hotspot> {
    let speed: Vec<f32> = res
        .velocity_m_s
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .collect();
    extract_scalar_hotspots(grid, &speed, "velocity_mag_m_s", top_k, |i| res.is_fluid[i])
}

fn extract_scalar_hotspots<F>(
    grid: &BrickGrid,
    vals: &[f32],
    quantity: &str,
    top_k: usize,
    mask: F,
) -> Vec<Hotspot>
where
    F: Fn(usize) -> bool,
{
    let h = grid.voxel_size;
    let mut candidates: Vec<(f64, [f32; 3], u16)> = Vec::new();
    for (b_id, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
        let base = b_id * BRICK_VOL;
        let ox = grid.origin[0] + (bx as usize * BRICK_DIM) as f32 * h;
        let oy = grid.origin[1] + (by as usize * BRICK_DIM) as f32 * h;
        let oz = grid.origin[2] + (bz as usize * BRICK_DIM) as f32 * h;
        for lz in 0..BRICK_DIM {
            let z = oz + (lz as f32 + 0.5) * h;
            for ly in 0..BRICK_DIM {
                let y = oy + (ly as f32 + 0.5) * h;
                for lx in 0..BRICK_DIM {
                    let idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    if idx >= vals.len() || !mask(idx) {
                        continue;
                    }
                    let v = vals[idx] as f64;
                    if v.is_finite() {
                        candidates.push((
                            v,
                            [ox + (lx as f32 + 0.5) * h, y, z],
                            unpack_region_id(grid.flags_region[idx]),
                        ));
                    }
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let min_sep_sq = (4.0 * h) * (4.0 * h);
    let mut out = Vec::new();
    for (val, pos, rid) in candidates {
        if out.len() >= top_k {
            break;
        }
        let too_close = out.iter().any(|hs: &Hotspot| {
            let dx = hs.position_m[0] - pos[0];
            let dy = hs.position_m[1] - pos[1];
            let dz = hs.position_m[2] - pos[2];
            dx * dx + dy * dy + dz * dz < min_sep_sq
        });
        if too_close {
            continue;
        }
        let reg = grid.regions.iter().find(|r| r.id == rid);
        out.push(Hotspot {
            rank: out.len() + 1,
            quantity: quantity.into(),
            value_si: val,
            position_m: pos,
            suggested_refine_radius_m: 3.0 * h,
            region_id: rid,
            region_name: reg.map(|r| r.name.clone()),
            entity_ref: reg.and_then(|r| r.entity_ref.clone()),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use blocks_core::{Feature, Material, SolverSettings};
    use blocks_puzzle::validate_package;

    #[test]
    fn session_end_to_end_rhai_structural_warm_start_compare_probe_and_puzzle_export() {
        let mut session = Session::new(512 * 1024 * 1024);

        // Two design iterations: 10mm vs 12mm thick cantilever via Box (with exact named faces)
        let m1 = session
            .load_geometry(LoadGeometryRequest {
                name: "cantilever_10mm".into(),
                source: GeometrySourceSpec::Box {
                    min_m: [0.0, 0.0, 0.0],
                    max_m: [0.10, 0.01, 0.01],
                },
                target_voxels: Some(20_000),
            })
            .unwrap();
        let m2 = session
            .load_geometry(LoadGeometryRequest {
                name: "cantilever_12mm".into(),
                source: GeometrySourceSpec::Box {
                    min_m: [0.0, 0.0, 0.0],
                    max_m: [0.10, 0.012, 0.01],
                },
                target_voxels: Some(20_000),
            })
            .unwrap();

        let make_study = |name: &str| StudySpec {
            name: name.into(),
            physics: Physics::SolidMechanics,
            solid_material: Some(Material::structural_steel()),
            fluid_material: None,
            features: vec![
                Feature {
                    id: "fix_root".into(),
                    feature_type: FeatureType::Fixed,
                    targets: vec!["x_min".into()],
                    values: BTreeMap::new(),
                },
                Feature {
                    id: "tip_load".into(),
                    feature_type: FeatureType::Force,
                    targets: vec!["x_max".into()],
                    values: BTreeMap::from([("y".into(), -500.0)]),
                },
            ],
            settings: SolverSettings {
                voxel_size_m: Some(0.0025),
                relative_tolerance: 1e-3,
                ..Default::default()
            },
        };

        let s1 = session
            .configure_study(&m1.model_id, make_study("iter1"), None)
            .unwrap();
        let s2 = session
            .configure_study(&m2.model_id, make_study("iter2"), None)
            .unwrap();

        let r1 = session
            .solve(&s1.study_id, SolveOptions::default(), None)
            .unwrap();
        assert!(!r1.warm_started);
        assert!(r1.estimates.max_displacement_m.unwrap() > 1e-4);

        // Warm re-solve on the same study should report warm_started = true.
        let r1_warm = session
            .solve(&s1.study_id, SolveOptions::default(), None)
            .unwrap();
        assert!(r1_warm.warm_started);

        let r2 = session
            .solve(&s2.study_id, SolveOptions::default(), None)
            .unwrap();
        let cmp = session.compare(&s1.study_id, &s2.study_id).unwrap();
        // Thicker beam (12mm vs 10mm) must be significantly stiffer (lower max_displacement) and heavier.
        let disp_delta = cmp
            .deltas
            .iter()
            .find(|d| d.metric == "max_displacement")
            .unwrap();
        assert!(disp_delta.delta_pct < -30.0, "expected stiffer beam, got {disp_delta:?}");
        assert!(r2.estimates.mass_kg.unwrap() > r1.estimates.mass_kg.unwrap());

        // Probe tip point & fixed region
        let pr = session
            .probe(
                &s1.study_id,
                ProbeQuery {
                    points_m: vec![[0.098, 0.005, 0.005]],
                    regions: vec!["x_min".into()],
                    top_k_hotspots: 3,
                },
            )
            .unwrap();
        assert_eq!(pr.points.len(), 1);
        assert!(pr.points[0].displacement_m.unwrap()[1] < -1e-4);
        assert!(!pr.regions.is_empty());

        // Export ADR 0101 Puzzle handoff package
        let tmp = std::env::temp_dir().join("blocks_engine_export_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let exp = session
            .export_puzzle(&s1.study_id, &tmp, Some("cantilever_v1"), true)
            .unwrap();
        let dm = validate_package(&tmp).unwrap();
        assert_eq!(dm.format, 1);
        assert!(exp.mesh_controls_count >= 1);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn session_conjugate_heat_transfer_solve_probe_and_vti_export() {
        let mut session = Session::new(512 * 1024 * 1024);
        let m = session
            .load_geometry(LoadGeometryRequest {
                name: "heated_block".into(),
                source: GeometrySourceSpec::Box {
                    min_m: [0.012, 0.008, 0.0],
                    max_m: [0.028, 0.024, 0.008],
                },
                target_voxels: None,
            })
            .unwrap();

        let spec = StudySpec {
            name: "inline_cht".into(),
            physics: Physics::ConjugateHeatTransfer,
            solid_material: Some(Material::aluminum_6061_t6()),
            fluid_material: Some(Material::air_20c()),
            features: vec![
                Feature {
                    id: "inlet".into(),
                    feature_type: FeatureType::VelocityInlet,
                    targets: vec!["x_min".into()],
                    values: BTreeMap::from([("U".into(), 0.25), ("T".into(), 293.15)]),
                },
                Feature {
                    id: "outlet".into(),
                    feature_type: FeatureType::PressureOutlet,
                    targets: vec!["x_max".into()],
                    values: BTreeMap::from([("p".into(), 0.0)]),
                },
                Feature {
                    id: "heater".into(),
                    feature_type: FeatureType::HeatFlux,
                    targets: vec!["z_min".into()],
                    values: BTreeMap::from([("Q".into(), 1.0)]),
                },
            ],
            settings: SolverSettings {
                voxel_size_m: Some(0.002),
                ..Default::default()
            },
        };

        let s = session
            .configure_study(
                &m.model_id,
                spec,
                Some(Aabb::new([0.0, 0.0, 0.0], [0.048, 0.032, 0.016])),
            )
            .unwrap();
        let res = session
            .solve(
                &s.study_id,
                SolveOptions {
                    fluid_max_steps: Some(400),
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        assert!(res.estimates.max_temperature_k.unwrap() > 298.0);
        assert!(res.estimates.pressure_drop_pa.unwrap() > 0.0);

        let pr = session
            .probe(
                &s.study_id,
                ProbeQuery {
                    points_m: vec![[0.020, 0.016, 0.004], [0.044, 0.016, 0.010]],
                    regions: vec![],
                    top_k_hotspots: 2,
                },
            )
            .unwrap();
        assert!(pr.points[0].temperature_k.unwrap() > pr.points[1].temperature_k.unwrap());

        let tmp = std::env::temp_dir().join("blocks_engine_cht_export_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let exp = session
            .export_puzzle(&s.study_id, &tmp, Some("heated_block_cht"), true)
            .unwrap();
        assert!(exp.vti_file.unwrap().exists());
        let dm = validate_package(&tmp).unwrap();
        assert!(dm.fields.iter().any(|f| f.name == "temperature_k"));
        assert!(dm.fields.iter().any(|f| f.name == "velocity_m_s"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
