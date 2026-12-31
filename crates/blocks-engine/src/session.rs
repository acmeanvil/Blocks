//! Core `Session` orchestrating GPU context, model/grid caching, warm-starts,
//! cancellation, probing, comparison, and study-bundle export (an inspection folder; the
//! handoff to a full-fidelity solver is Sprint's own Puzzle-project export).

use std::collections::HashMap;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use blocks_cht::{ChtProblem, ChtResult, ChtSolver, ChtThermalBc, two_grid_cht_estimate};
use blocks_core::{
    Aabb, BackendPreference, BlocksError, FeatureRegion, FeatureTarget, FeatureType, Hotspot,
    InterpretedFeature, InterpretedTarget, Physics, PhysicsFlag, Result, ResultFieldKind,
    SolveProgress, StudySpec, check_cancelled, units,
};
use blocks_fluid::{
    DomainFace, FluidBc, FluidFrame, FluidProblem, FluidResult, LbmConfig, LbmSolver,
    pressure_drop_pa, solve_sequenced_on, two_grid_pressure_drop_estimate,
};
use blocks_geometry::{
    CylinderSdf, FeatureSdf, FidgetSource, GeometrySource, MeshSource, SphereSdf,
};
use blocks_gpu::{ComputeBackend, WgpuBackend};
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, DomainMode, unpack_region_id};
use blocks_puzzle::{
    DesignParameter, EstimateScalars, ExportOptions, ExportPolicy, PartKind, StudyBundle, VtiField,
    export_study_bundle_with_policy, load_design_package_mesh, sprint_mesh_to_geometry,
};
use blocks_solid::{
    AgfemStructuralSolver, ElementStress, LocalPatchRefiner, MAX_MODAL_MODES, ModalResult,
    ModalSolver, NodalVoxelMap, StructuralBc, StructuralProblem, StructuralResult,
    StructuralSolver, two_level_modal_estimate, two_level_structural_estimate,
    two_level_structural_estimate_with,
};
use blocks_thermal::{
    SbmThermalSolver, ThermalProblem, ThermalResult, ThermalSolver, two_level_thermal_estimate,
    two_level_thermal_estimate_with,
};

use crate::fields::{self, MIN_STRESS_FOR_SAFETY_FACTOR_PA};
use crate::types::{
    CompareDelta, CompareReport, FieldBuffer, FieldValue, GeometrySourceSpec, LoadGeometryRequest,
    ModeInfo, ModelSummary, ProbeFieldValue, ProbePointResult, ProbeQuery, ProbeRegionResult,
    ProbeResponse, ResultFieldInfo, SolveOptions, SolveSummary, StudySummary,
};

/// `SolveSummary::backend_used` for work that ran on the Rayon CPU path.
pub const CPU_BACKEND: &str = "cpu (rayon)";
/// `EstimatedUncertainty::method` when hotspot patch refinement supplied the peak estimate.
pub const METHOD_PATCH_REFINEMENT: &str = "v2_local_patch_refinement_h_over_2";
/// Info flag: the GPU could not take the job (buffers over the device limits, device lost,
/// validation or out-of-memory error) and the solve ran on the CPU instead.
pub const FLAG_GPU_FALLBACK_CPU: &str = "gpu_fallback_cpu";

/// Smallest budget the constructors accept (smaller requests are raised to this).
const MIN_SESSION_BUDGET_BYTES: usize = 64 * 1024 * 1024;

// Memory model used by the pre-solve guard (S-6 / N-9). Bytes are counted from the arrays the
// solvers actually allocate, per voxel slot (`active_bricks * 512`) or per active solid voxel.
/// `BrickGrid`: phi, vol_frac, surf_area (f32) + normal, flags (u32) + material (u16).
const GRID_BYTES_PER_SLOT: usize = 22;
/// D3Q19 LBM: two population buffers (2 x 76) + returned populations (76) + Bouzidi link
/// fractions (72) + macro state (16) + node type (4) + velocity/pressure/mask result (17).
const LBM_BYTES_PER_SLOT: usize = 337;
/// CHT energy stage on top of the LBM: 7-point f64 operator (56) + rhs (8) + eight BiCGSTAB
/// work vectors (64) + f64/f32 temperature (12) + coarse levels (~1/7 of the above).
const CHT_ENERGY_BYTES_PER_SLOT: usize = 160;
/// Thermal GMG-PCG: system arrays (28) + six PCG vectors and three V-cycle temporaries (36)
/// + result (4) + coarse levels.
const THERMAL_BYTES_PER_SLOT: usize = 136;
/// Structural GMG-PCG per active voxel: element tables (56), node tables and 3x3 inverse
/// diagonal (37), rhs/Dirichlet (24), five f64 PCG vectors (120), f32 V-cycle temporaries (48),
/// prolongation lists (~90), coarse levels (~1/7), result displacement/stress/vM (~80).
const SOLID_BYTES_PER_ACTIVE_VOXEL: usize = 500;
/// The `2h` companion solve (error estimate or grid sequencing) adds one eighth.
const COMPANION_SOLVE_NUM: usize = 9;
const COMPANION_SOLVE_DEN: usize = 8;

/// Upper bound on automatically chosen LBM steps (N-5). Reaching it is reported.
const MAX_AUTO_LBM_STEPS: usize = 20_000;
/// Flow-through times the automatic LBM step budget covers.
const LBM_FLOW_THROUGH_PASSES: f64 = 3.0;
/// Cell Reynolds number the coarse-grid viscosity floor enforces.
const MAX_CELL_REYNOLDS: f64 = 20.0;

struct ModelRecord {
    name: String,
    source: Arc<dyn GeometrySource>,
    source_path: Option<PathBuf>,
    part_kind: PartKind,
    parameters: Vec<DesignParameter>,
    /// Cached BrickGrid keyed by `(voxel_size_bits, domain_mode_key)` for instant warm re-solves.
    cached_grid: Option<(u32, u64, Arc<BrickGrid>)>,
}

pub(crate) enum CachedSolveField {
    Solid {
        result: StructuralResult,
        modal: Option<ModalResult>,
        /// Per-voxel-slot von Mises stress [Pa] (same indexing as `BrickGrid`), from the
        /// recovered nodal stress field: the surface value on voxels at the surface.
        voxel_vm_pa: Vec<f32>,
        /// Nodes of `result` on the voxel slots.
        voxel_map: NodalVoxelMap,
        /// Nodes of `modal` on the voxel slots, when they are not the nodes of `result`.
        modal_map: Option<NodalVoxelMap>,
    },
    /// A modal-only solve (supports and mass, no load): mode shapes but no static result.
    Modal {
        modal: ModalResult,
        modal_map: NodalVoxelMap,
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

fn modal_bytes(m: &ModalResult) -> usize {
    m.node_grid_coords.capacity() * size_of::<[u32; 3]>()
        + m.mode_shapes
            .iter()
            .map(|s| s.capacity() * size_of::<f32>())
            .sum::<usize>()
}

fn check_modal(m: &ModalResult) -> Result<()> {
    for shape in &m.mode_shapes {
        check_len("mode shape", shape.len(), m.node_grid_coords.len() * 3)?;
    }
    Ok(())
}

fn fluid_result_bytes(r: &FluidResult) -> usize {
    r.velocity_m_s.capacity() * size_of::<[f32; 3]>()
        + r.pressure_pa.capacity() * size_of::<f32>()
        + r.is_fluid.capacity()
        + r.populations.capacity() * size_of::<f32>()
}

fn check_len(what: &str, got: usize, want: usize) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(BlocksError::SolverFailure(format!(
            "internal consistency: {what} has {got} entries but the stored grid has {want}; refusing to index it"
        )))
    }
}

fn check_fluid_lengths(r: &FluidResult, slots: usize) -> Result<()> {
    check_len("fluid velocity field", r.velocity_m_s.len(), slots)?;
    check_len("fluid pressure field", r.pressure_pa.len(), slots)?;
    check_len("fluid mask", r.is_fluid.len(), slots)
}

impl CachedSolveField {
    /// Heap bytes held by the cached result (session cache accounting).
    fn heap_bytes(&self) -> usize {
        match self {
            Self::Solid {
                result,
                modal,
                voxel_vm_pa,
                voxel_map,
                modal_map,
            } => {
                result.nodal_displacement_m.capacity() * size_of::<f32>()
                    + result.node_grid_coords.capacity() * size_of::<[u32; 3]>()
                    + result.element_stresses.capacity() * size_of::<ElementStress>()
                    + result.nodal_stress_pa.capacity() * size_of::<[f32; 6]>()
                    + result.nodal_von_mises_pa.capacity() * size_of::<f32>()
                    + voxel_vm_pa.capacity() * size_of::<f32>()
                    + voxel_map.heap_bytes()
                    + modal_map.as_ref().map_or(0, NodalVoxelMap::heap_bytes)
                    + modal.as_ref().map_or(0, modal_bytes)
            }
            Self::Modal { modal, modal_map } => modal_bytes(modal) + modal_map.heap_bytes(),
            Self::Thermal { result } => result.temperature_k.capacity() * size_of::<f32>(),
            Self::Fluid { result } => fluid_result_bytes(result),
            Self::Cht { result } => {
                result.temperature_k.capacity() * size_of::<f32>()
                    + fluid_result_bytes(&result.fluid)
            }
        }
    }

    /// Every field must be indexed by exactly `grid` (N-7); a mismatch is an error, never an
    /// out-of-bounds read or a silently truncated field.
    fn check_against(&self, grid: &BrickGrid) -> Result<()> {
        let slots = grid.total_voxel_slots();
        match self {
            Self::Solid {
                result,
                modal,
                voxel_vm_pa,
                ..
            } => {
                check_len("von Mises field", voxel_vm_pa.len(), slots)?;
                if let Some(m) = modal {
                    check_modal(m)?;
                }
                check_len(
                    "nodal displacement field",
                    result.nodal_displacement_m.len(),
                    result.node_grid_coords.len() * 3,
                )
            }
            Self::Modal { modal, .. } => check_modal(modal),
            Self::Thermal { result } => {
                check_len("temperature field", result.temperature_k.len(), slots)
            }
            Self::Fluid { result } => check_fluid_lengths(result, slots),
            Self::Cht { result } => {
                check_len("temperature field", result.temperature_k.len(), slots)?;
                check_fluid_lengths(&result.fluid, slots)
            }
        }
    }
}

struct StudyRecord {
    model_id: String,
    spec: StudySpec,
    fluid_domain: Option<Aabb>,
    last_grid: Option<Arc<BrickGrid>>,
    last_summary: Option<SolveSummary>,
    last_field: Option<CachedSolveField>,
    /// Session clock value of the last solve/probe/export (LRU eviction order).
    last_used: AtomicU64,
    /// `true` once the fields were evicted to stay inside the memory budget.
    evicted: bool,
}

/// Long-lived in-process or daemon analysis session holding persistent GPU state,
/// geometry/grid caches, and warm-start solution buffers.
pub struct Session {
    gpu: Option<Arc<WgpuBackend>>,
    models: HashMap<String, ModelRecord>,
    studies: HashMap<String, StudyRecord>,
    memory_budget_bytes: usize,
    next_id: AtomicU64,
    /// Eight hex digits drawn once per session and carried by every id it hands out, so an id
    /// from an earlier session (for example before a daemon restart) can never name a
    /// different model or study in this one.
    id_nonce: String,
    clock: AtomicU64,
}

/// A fresh 32-bit session nonce as eight lowercase hex digits. `RandomState` is keyed from the
/// operating system's random source; the clock and process id are mixed in as well.
fn new_session_nonce() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u32(std::process::id());
    if let Ok(t) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        h.write_u128(t.as_nanos());
    }
    format!("{:08x}", h.finish() as u32)
}

fn is_cancelled(e: &BlocksError) -> bool {
    matches!(e, BlocksError::Cancelled(_))
}

impl Session {
    /// Create a new `Session` with a VRAM/RAM memory budget (default recommendation: 1–2 GiB).
    /// Automatically initializes the `wgpu` Metal/Vulkan/DX12 backend when available.
    /// Budgets below 64 MiB are raised to 64 MiB; use [`Session::set_memory_budget_bytes`] for
    /// an exact value.
    pub fn new(memory_budget_bytes: usize) -> Self {
        let mut s = Self::new_cpu_only(memory_budget_bytes);
        s.gpu = WgpuBackend::new().ok().map(Arc::new);
        s
    }

    /// Create a deterministic CPU-only `Session` (useful for GPU-less CI or unit tests).
    pub fn new_cpu_only(memory_budget_bytes: usize) -> Self {
        Self {
            gpu: None,
            models: HashMap::new(),
            studies: HashMap::new(),
            memory_budget_bytes: memory_budget_bytes.max(MIN_SESSION_BUDGET_BYTES),
            next_id: AtomicU64::new(1),
            id_nonce: new_session_nonce(),
            clock: AtomicU64::new(1),
        }
    }

    pub fn backend_name(&self) -> String {
        self.gpu
            .as_ref()
            .map(|g| g.name().to_string())
            .unwrap_or_else(|| CPU_BACKEND.into())
    }

    pub fn memory_budget_bytes(&self) -> usize {
        self.memory_budget_bytes
    }

    /// Set the memory budget exactly (no 64 MiB floor) and evict least-recently-used study
    /// results until the cache fits. Returns the ids of the studies whose results were evicted.
    pub fn set_memory_budget_bytes(&mut self, bytes: usize) -> Vec<String> {
        self.memory_budget_bytes = bytes;
        self.evict_to_fit(0, None)
    }

    /// Heap bytes currently held by cached grids and solved fields (each shared grid counted once).
    pub fn cached_bytes(&self) -> usize {
        let mut seen: Vec<*const BrickGrid> = Vec::new();
        let mut total = 0usize;
        let grids = self
            .models
            .values()
            .filter_map(|m| m.cached_grid.as_ref().map(|(_, _, g)| g))
            .chain(self.studies.values().filter_map(|s| s.last_grid.as_ref()));
        for g in grids {
            let p = Arc::as_ptr(g);
            if !seen.contains(&p) {
                seen.push(p);
                total = total.saturating_add(g.heap_bytes());
            }
        }
        for s in self.studies.values() {
            if let Some(f) = &s.last_field {
                total = total.saturating_add(f.heap_bytes());
            }
        }
        total
    }

    /// Ids of all models / studies currently held by the session.
    pub fn model_ids(&self) -> Vec<String> {
        let mut v: Vec<String> = self.models.keys().cloned().collect();
        v.sort();
        v
    }

    pub fn study_ids(&self) -> Vec<String> {
        let mut v: Vec<String> = self.studies.keys().cloned().collect();
        v.sort();
        v
    }

    /// Remove a study and free its cached grid reference and solved fields.
    pub fn drop_study(&mut self, study_id: &str) -> Result<()> {
        self.studies
            .remove(study_id)
            .map(|_| ())
            .ok_or_else(|| BlocksError::NotFound(format!("unknown study_id '{study_id}'")))
    }

    /// Remove a model, its cached grid and every study configured on it. Returns the ids of the
    /// studies that were dropped with it.
    pub fn drop_model(&mut self, model_id: &str) -> Result<Vec<String>> {
        if self.models.remove(model_id).is_none() {
            return Err(BlocksError::NotFound(format!(
                "unknown model_id '{model_id}'"
            )));
        }
        let mut dropped: Vec<String> = self
            .studies
            .iter()
            .filter(|(_, s)| s.model_id == model_id)
            .map(|(id, _)| id.clone())
            .collect();
        dropped.sort();
        for id in &dropped {
            self.studies.remove(id);
        }
        Ok(dropped)
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    /// Evict least-recently-used study results (and the grid cache of their model) until
    /// `cached_bytes() + extra_bytes <= memory_budget_bytes` or only `protect_study` is left.
    fn evict_to_fit(&mut self, extra_bytes: usize, protect_study: Option<&str>) -> Vec<String> {
        let protect_model: Option<String> = protect_study
            .and_then(|id| self.studies.get(id))
            .map(|s| s.model_id.clone());
        let mut evicted = Vec::new();
        while self.cached_bytes().saturating_add(extra_bytes) > self.memory_budget_bytes {
            let lru = self
                .studies
                .iter()
                .filter(|(id, s)| {
                    Some(id.as_str()) != protect_study
                        && (s.last_field.is_some() || s.last_grid.is_some())
                })
                .min_by_key(|(_, s)| s.last_used.load(Ordering::Relaxed))
                .map(|(id, s)| (id.clone(), s.model_id.clone()));
            if let Some((id, model_id)) = lru {
                if let Some(s) = self.studies.get_mut(&id) {
                    s.last_grid = None;
                    s.last_field = None;
                    s.evicted = true;
                }
                if protect_model.as_deref() != Some(model_id.as_str())
                    && let Some(m) = self.models.get_mut(&model_id)
                {
                    m.cached_grid = None;
                }
                evicted.push(id);
                continue;
            }
            // No study results left to evict: drop grid caches of other models.
            let other_grid = self.models.iter_mut().find(|(id, m)| {
                m.cached_grid.is_some() && protect_model.as_deref() != Some(id.as_str())
            });
            match other_grid {
                Some((_, m)) => m.cached_grid = None,
                None => break,
            }
        }
        evicted
    }

    /// Solved state of a study, or a specific error when it is unknown, unsolved or evicted.
    fn solved(
        &self,
        study_id: &str,
    ) -> Result<(
        &StudyRecord,
        &Arc<BrickGrid>,
        &CachedSolveField,
        &SolveSummary,
    )> {
        let st = self
            .studies
            .get(study_id)
            .ok_or_else(|| BlocksError::NotFound(format!("unknown study_id '{study_id}'")))?;
        match (&st.last_grid, &st.last_field, &st.last_summary) {
            (Some(grid), Some(field), Some(summary)) => {
                field.check_against(grid)?;
                st.last_used.store(self.tick(), Ordering::Relaxed);
                Ok((st, grid, field, summary))
            }
            _ if st.evicted => Err(BlocksError::NotSolved(format!(
                "results of study '{study_id}' were evicted from the session cache to stay within the memory budget; solve it again"
            ))),
            _ => Err(BlocksError::NotSolved(format!(
                "study '{study_id}' has not been solved yet"
            ))),
        }
    }

    fn alloc_id(&self, prefix: &str) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{}_{n}", self.id_nonce)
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
    /// ADR 0101 design-package folder, or primitive).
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

    /// Choose a voxel size for a part, or assess a given one, before solving it. Nothing is stored.
    pub fn plan_voxel_size(
        &self,
        req: &crate::plan::VoxelPlanRequest,
    ) -> Result<crate::plan::VoxelPlan> {
        let (source, ..) = build_geometry_source(&req.source)?;
        crate::plan::plan_voxel_size(source.as_ref(), req, self.memory_budget_bytes)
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
        let rec = self
            .models
            .get_mut(model_id)
            .ok_or_else(|| BlocksError::NotFound(format!("unknown model_id '{model_id}'")))?;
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
            return Err(BlocksError::NotFound(format!(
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
                last_used: AtomicU64::new(0),
                evicted: false,
            },
        );
        Ok(summary)
    }

    /// Run (or warm-start re-solve) a configured study with optional cooperative cancellation.
    ///
    /// Nothing is cached unless the solve completes: a cancelled or failed solve leaves the
    /// previous results, warm-start buffers and grid cache exactly as they were and returns
    /// `BlocksError::Cancelled` / the solver error.
    pub fn solve(
        &mut self,
        study_id: &str,
        opts: SolveOptions,
        cancel: Option<&AtomicBool>,
    ) -> Result<SolveSummary> {
        self.solve_with_progress(study_id, opts, cancel, None)
    }

    /// [`Self::solve`] reporting progress. `progress` is called on the calling thread, from
    /// inside the solver loops, once per iteration (per stability check for the LBM time
    /// stepping), so it must be cheap and must not call back into the session.
    ///
    /// `phase` names the loop (`structural_pcg`, `agfem_pcg`, `thermal_pcg`,
    /// `thermal_sbm_pcg`, `lbm_time_stepping`, `cht_energy_bicgstab`, `modal_subspace`),
    /// prefixed by the stage it runs in when that is not the main solve (`error_estimate/`,
    /// `patch_refinement/`, `modal/`, `modal_error_estimate/`); a stage announces itself once
    /// with iteration 0. `fraction` is set only for `lbm_time_stepping`, as the share of the
    /// step budget used (the run ends sooner when the flow turns steady); for the
    /// residual-driven loops it is `None`, because how many iterations remain is not known.
    pub fn solve_with_progress(
        &mut self,
        study_id: &str,
        opts: SolveOptions,
        cancel: Option<&AtomicBool>,
        progress: Option<&dyn Fn(&SolveProgress)>,
    ) -> Result<SolveSummary> {
        blocks_core::progress::with_sink(progress, || self.solve_inner(study_id, opts, cancel))
    }

    fn solve_inner(
        &mut self,
        study_id: &str,
        opts: SolveOptions,
        cancel: Option<&AtomicBool>,
    ) -> Result<SolveSummary> {
        check_cancelled(cancel, "before the solve started")?;
        if opts.modal_modes > MAX_MODAL_MODES {
            return Err(BlocksError::InvalidParameter(format!(
                "modal_modes = {} exceeds the supported maximum of {MAX_MODAL_MODES}",
                opts.modal_modes
            )));
        }

        let (model_id, spec, fluid_domain) = {
            let st = self
                .studies
                .get(study_id)
                .ok_or_else(|| BlocksError::NotFound(format!("unknown study_id '{study_id}'")))?;
            (st.model_id.clone(), st.spec.clone(), st.fluid_domain)
        };

        let source = {
            let mr = self
                .models
                .get(&model_id)
                .ok_or_else(|| BlocksError::NotFound(format!("unknown model_id '{model_id}'")))?;
            Arc::clone(&mr.source)
        };

        let h = opts
            .voxel_size_m
            .or(spec.settings.voxel_size_m)
            .unwrap_or_else(|| {
                recommend_voxel_size(source.bounds(), spec.settings.target_active_voxels)
            });
        if !(h.is_finite() && h > 0.0) {
            return Err(BlocksError::InvalidParameter(format!(
                "voxel_size_m = {h} must be finite and > 0"
            )));
        }

        let is_fluid = matches!(
            spec.physics,
            Physics::FluidFlow | Physics::ConjugateHeatTransfer
        );
        let domain_mode = if is_fluid {
            // The wake needs room on the side the flow leaves through.
            let outlet = spec
                .features
                .iter()
                .find(|f| f.feature_type == FeatureType::PressureOutlet)
                .and_then(|f| single_face_target(f).ok())
                .unwrap_or(DomainFace::XMax);
            let dom =
                fluid_domain.unwrap_or_else(|| default_fluid_domain(source.bounds(), h, outlet));
            DomainMode::SolidAndFluid { domain_bounds: dom }
        } else {
            DomainMode::SolidOnly
        };

        // Memory guard, stage 1 (before anything is allocated): the brick-rounded box is exactly
        // what a fluid grid allocates, and an upper bound on what a solid grid can allocate.
        let budget = self.memory_budget_bytes;
        let budget_mb = budget as f64 / (1024.0 * 1024.0);
        let (box_size, pad_voxels) = match domain_mode {
            DomainMode::SolidOnly => (source.bounds().size(), 2.371f64),
            DomainMode::SolidAndFluid { domain_bounds } => (domain_bounds.size(), 0.0),
        };
        let box_slots = bounding_slots(box_size, h, pad_voxels);
        let per_slot = match spec.physics {
            Physics::FluidFlow => GRID_BYTES_PER_SLOT + LBM_BYTES_PER_SLOT,
            Physics::ConjugateHeatTransfer => {
                GRID_BYTES_PER_SLOT + LBM_BYTES_PER_SLOT + CHT_ENERGY_BYTES_PER_SLOT
            }
            Physics::SolidMechanics | Physics::HeatTransfer => GRID_BYTES_PER_SLOT,
        };
        let pre_bytes = box_slots * per_slot as f64;
        if !pre_bytes.is_finite() || pre_bytes > budget as f64 {
            return Err(BlocksError::MemoryBudgetExceeded(format!(
                "voxel_size_m={h:.6} needs about {:.0} MB for {box_slots:.3e} voxel slots ({per_slot} B/slot, {:?}); the session budget is {budget_mb:.0} MB. Use a coarser voxel size or a smaller domain.",
                pre_bytes / (1024.0 * 1024.0),
                spec.physics
            )));
        }

        // Reuse the cached BrickGrid if geometry + spacing + domain match; a newly built grid
        // is only cached once the solve has succeeded.
        let mode_key = domain_mode_key(&domain_mode);
        let cached = self
            .models
            .get(&model_id)
            .and_then(|mr| match &mr.cached_grid {
                Some((h_bits, mk, g))
                    if *h_bits == h.to_bits()
                        && *mk == mode_key
                        && g.geometry_hash == source.content_hash() =>
                {
                    Some(Arc::clone(g))
                }
                _ => None,
            });
        let grid_is_new = cached.is_none();
        let grid = match cached {
            Some(g) => g,
            None => {
                blocks_core::progress::report("grid_build", 0, None, None);
                Arc::new(BrickGrid::build(source.as_ref(), h, domain_mode)?)
            }
        };
        check_cancelled(cancel, "after the grid build")?;

        // Memory guard, stage 2: exact slot and active-voxel counts.
        let slots = grid.total_voxel_slots();
        let solid_voxels = grid.stats.interior_solid_voxels + grid.stats.cut_boundary_voxels;
        let working_bytes = match spec.physics {
            Physics::SolidMechanics => solid_bytes(slots, solid_voxels, opts.modal_modes),
            Physics::HeatTransfer => thermal_bytes(slots),
            // The 2h pressure-drop comparison solve (and grid sequencing) adds one eighth.
            Physics::FluidFlow => companion(slots.saturating_mul(LBM_BYTES_PER_SLOT)),
            Physics::ConjugateHeatTransfer => {
                // The 2h comparison solve (and grid sequencing) adds one eighth.
                companion(slots.saturating_mul(LBM_BYTES_PER_SLOT + CHT_ENERGY_BYTES_PER_SLOT))
            }
        };
        let required = grid.heap_bytes().saturating_add(working_bytes);
        if required > budget {
            return Err(BlocksError::MemoryBudgetExceeded(format!(
                "this {:?} solve needs about {:.0} MB ({slots} voxel slots, {solid_voxels} solid voxels at voxel_size_m={h:.6}); the session budget is {budget_mb:.0} MB. Use a coarser voxel size.",
                spec.physics,
                required as f64 / (1024.0 * 1024.0)
            )));
        }
        // Make room by evicting least-recently-used results of other studies.
        let extra = if grid_is_new { required } else { working_bytes };
        self.evict_to_fit(extra, Some(study_id));

        // N-8: a GPU that already faulted is not handed a job. An explicit GPU request fails
        // with the reason; `auto` falls back to the CPU and says so in the report.
        let mut gpu_fallback: Option<String> = None;
        let gpu_ref: Option<&WgpuBackend> = match spec.settings.backend {
            BackendPreference::Cpu => None,
            BackendPreference::Gpu => {
                let g = self.gpu.as_deref().ok_or_else(|| {
                    BlocksError::GpuUnavailable(
                        "GPU requested but no wgpu adapter initialized".into(),
                    )
                })?;
                g.ensure_healthy()?;
                Some(g)
            }
            BackendPreference::Auto => match self.gpu.as_deref() {
                Some(g) => match g.ensure_healthy() {
                    Ok(()) => Some(g),
                    Err(e) => {
                        gpu_fallback = Some(e.to_string());
                        None
                    }
                },
                None => None,
            },
        };
        let auto_backend = matches!(spec.settings.backend, BackendPreference::Auto);

        let mut outcome = {
            let st = self
                .studies
                .get(study_id)
                .ok_or_else(|| BlocksError::NotFound(format!("unknown study_id '{study_id}'")))?;
            let run = |gpu: Option<&WgpuBackend>| {
                solve_physics(
                    &spec,
                    &opts,
                    &grid,
                    source.as_ref(),
                    gpu,
                    st.last_field.as_ref(),
                    cancel,
                )
            };
            match run(gpu_ref) {
                // The job did not fit the device, or the device failed under it: the same
                // solve is run again on the CPU. Any other error is the solve's own.
                Err(BlocksError::GpuUnavailable(why)) if auto_backend && gpu_ref.is_some() => {
                    gpu_fallback = Some(why);
                    run(None)?
                }
                other => other?,
            }
        };
        // A geometry script that failed while a solver sampled it (wall distances, boundary
        // shifts) invalidates the result even though the grid itself was built.
        if let Some(why) = source.evaluation_error() {
            return Err(BlocksError::InvalidGeometry(format!(
                "geometry evaluation failed during the solve: {why}"
            )));
        }
        let mut extra_flags = source.ingestion_flags();
        if let Some(why) = gpu_fallback {
            extra_flags.push(PhysicsFlag::info(
                FLAG_GPU_FALLBACK_CPU,
                format!("The GPU could not run this solve, so it ran on the CPU: {why}"),
            ));
        }
        if !extra_flags.is_empty() {
            outcome.confidence.physics_flags.extend(extra_flags);
            outcome.confidence.regrade();
        }
        let interpreted_features = interpret_features(&spec, &grid)?;
        // The stored grid is the grid the fields were computed on, and they must match it.
        outcome.field.check_against(&grid)?;

        let summary = SolveSummary {
            study_id: study_id.into(),
            model_id: model_id.clone(),
            physics: spec.physics,
            backend_used: outcome.backend_used,
            warm_started: outcome.warm_started,
            voxel_size_m: grid.voxel_size,
            active_bricks: grid.stats.active_bricks,
            active_voxels: grid.stats.interior_solid_voxels
                + grid.stats.cut_boundary_voxels
                + grid.stats.interior_fluid_voxels,
            estimates: outcome.estimates,
            hotspots: outcome.hotspots,
            confidence: outcome.confidence,
            fluid_viscosity_ratio: outcome.fluid_viscosity_ratio,
            fluid_physical_reynolds: outcome.fluid_physical_reynolds,
            fluid_effective_reynolds: outcome.fluid_effective_reynolds,
            modal_converged: outcome.modal_converged,
            interpreted_features,
            modes: outcome.modes,
            modal_confidence: outcome.modal_confidence,
        };

        // Commit: only a completed solve reaches this point.
        if grid_is_new && let Some(mr) = self.models.get_mut(&model_id) {
            mr.cached_grid = Some((h.to_bits(), mode_key, Arc::clone(&grid)));
        }
        let tick = self.tick();
        let st = self
            .studies
            .get_mut(study_id)
            .ok_or_else(|| BlocksError::NotFound(format!("unknown study_id '{study_id}'")))?;
        st.last_grid = Some(grid);
        st.last_summary = Some(summary.clone());
        st.last_field = Some(outcome.field);
        st.evicted = false;
        st.last_used.store(tick, Ordering::Relaxed);
        self.evict_to_fit(0, Some(study_id));
        Ok(summary)
    }

    /// Query solved fields at arbitrary world-space coordinates, named regions, or top-K hotspots.
    pub fn probe(&self, study_id: &str, query: ProbeQuery) -> Result<ProbeResponse> {
        let (st, grid, field, summary) = self.solved(study_id)?;

        // Every field of the study on the voxel slots, once, when there are points to read.
        let point_fields: Vec<fields::SlotField> = if query.points_m.is_empty() {
            Vec::new()
        } else {
            let material = st.spec.solid_material.as_ref();
            fields::available_names(st.spec.physics, field, material)
                .iter()
                .map(|name| fields::slot_field(st.spec.physics, grid, field, material, name))
                .collect::<Result<_>>()?
        };

        let mut points = Vec::with_capacity(query.points_m.len());
        for &p in &query.points_m {
            let vidx = grid.voxel_index_at(p);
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
                fields: Vec::new(),
            };
            if let Some(i) = vidx {
                for f in &point_fields {
                    if let Some(value) = f.value_at(i) {
                        pr.fields.push(ProbeFieldValue {
                            name: f.name.clone(),
                            unit: f.unit.clone(),
                            kind: f.kind,
                            value,
                        });
                    }
                }
            }
            match field {
                CachedSolveField::Solid {
                    result,
                    voxel_vm_pa,
                    ..
                } => {
                    if let Some(i) = vidx {
                        let vm = voxel_vm_pa[i] as f64;
                        pr.von_mises_pa = Some(vm);
                        if let Some(yield_pa) = st
                            .spec
                            .solid_material
                            .as_ref()
                            .and_then(|m| m.yield_strength_pa)
                            && vm > MIN_STRESS_FOR_SAFETY_FACTOR_PA
                        {
                            // The same number as the `safety_factor` row (the field is f32).
                            pr.safety_factor = Some(((yield_pa / vm) as f32) as f64);
                        }
                    }
                    // The typed member and the `displacement` row are the same number: the
                    // voxel's value where it has one, else the nearest solved node (a point
                    // just outside the body), which then gets rows of its own.
                    let row = pr.fields.iter().find_map(|f| match f.value {
                        FieldValue::Vector(v)
                            if f.name == blocks_core::capabilities::FIELD_DISPLACEMENT =>
                        {
                            Some([v[0] as f32, v[1] as f32, v[2] as f32])
                        }
                        _ => None,
                    });
                    if let Some(u) = row {
                        pr.displacement_m = Some(u);
                    } else if let Some(u) = nearest_nodal_displacement(grid, result, p) {
                        pr.displacement_m = Some(u);
                        let v = [u[0] as f64, u[1] as f64, u[2] as f64];
                        pr.fields.push(ProbeFieldValue {
                            name: blocks_core::capabilities::FIELD_DISPLACEMENT.into(),
                            unit: units::METRE.into(),
                            kind: ResultFieldKind::Vector,
                            value: FieldValue::Vector(v),
                        });
                        pr.fields.push(ProbeFieldValue {
                            name: blocks_core::capabilities::FIELD_DISPLACEMENT_MAGNITUDE.into(),
                            unit: units::METRE.into(),
                            kind: ResultFieldKind::Scalar,
                            value: FieldValue::Scalar(
                                (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(),
                            ),
                        });
                    }
                }
                CachedSolveField::Modal { .. } => {}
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
                        CachedSolveField::Fluid { .. } | CachedSolveField::Modal { .. } => {}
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
                    avg_temperature_k: (has_temp && count > 0).then_some(t_sum / count as f64),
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
        // Summaries outlive field eviction, so an evicted study can still be compared. Unknown
        // ids are `NotFound`; a study that was never solved is `NotSolved`.
        let summary_of = |id: &str| -> Result<&SolveSummary> {
            self.studies
                .get(id)
                .ok_or_else(|| BlocksError::NotFound(format!("unknown study_id '{id}'")))?
                .last_summary
                .as_ref()
                .ok_or_else(|| {
                    BlocksError::NotSolved(format!("study '{id}' has not been solved yet"))
                })
        };
        let sa = summary_of(study_a)?;
        let sb = summary_of(study_b)?;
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
                let pct = if va.abs() > 1e-18 {
                    100.0 * d / va
                } else {
                    0.0
                };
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
        push_opt("mass", units::KILOGRAM, ea.mass_kg, eb.mass_kg);
        push_opt(
            "max_displacement",
            units::METRE,
            ea.max_displacement_m,
            eb.max_displacement_m,
        );
        push_opt(
            "peak_von_mises",
            units::PASCAL,
            ea.peak_von_mises_pa,
            eb.peak_von_mises_pa,
        );
        push_opt(
            "min_safety_factor",
            units::DIMENSIONLESS,
            ea.min_safety_factor,
            eb.min_safety_factor,
        );
        push_opt(
            "max_temperature",
            units::KELVIN,
            ea.max_temperature_k,
            eb.max_temperature_k,
        );
        push_opt(
            "total_heat_flow",
            units::WATT,
            ea.total_heat_flow_w,
            eb.total_heat_flow_w,
        );
        push_opt(
            "pressure_drop",
            units::PASCAL,
            ea.pressure_drop_pa,
            eb.pressure_drop_pa,
        );
        push_opt(
            "drag_force",
            units::NEWTON,
            ea.drag_force_n,
            eb.drag_force_n,
        );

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

    /// Write a solved study to `out_dir` as a study bundle for inspection: the estimate JSON,
    /// the geometry (or a labelled proxy of it) and, with `write_vti`, the solved fields.
    ///
    /// This is not a handoff to a full-fidelity solver; that is Sprint's own Puzzle-project
    /// export. With `overwrite == false` an existing non-empty `out_dir` is refused; with
    /// `overwrite == true` only the bundle's own files are replaced.
    pub fn export_study_bundle(
        &self,
        study_id: &str,
        out_dir: &Path,
        design_name: Option<&str>,
        write_vti: bool,
        overwrite: bool,
    ) -> Result<StudyBundle> {
        let (st, grid, field, summary) = self.solved(study_id)?;
        let mr = self.models.get(&st.model_id).ok_or_else(|| {
            BlocksError::NotFound(format!(
                "model '{}' of study '{study_id}' no longer exists",
                st.model_id
            ))
        })?;

        let mut extra_vti_fields = Vec::new();
        if write_vti {
            match field {
                CachedSolveField::Solid { voxel_vm_pa, .. } => {
                    extra_vti_fields.push(VtiField {
                        name: "von_mises_pa".into(),
                        role: "von_mises_stress".into(),
                        unit: units::PASCAL.into(),
                        components: 1,
                        values: voxel_vm_pa.clone(),
                        default_value: 0.0,
                    });
                }
                // A modal-only solve has no static field to write.
                CachedSolveField::Modal { .. } => {}
                CachedSolveField::Thermal { result } => {
                    extra_vti_fields.push(VtiField {
                        name: "temperature_k".into(),
                        role: "temperature".into(),
                        unit: units::KELVIN.into(),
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
                        unit: units::METRE_PER_SECOND.into(),
                        components: 3,
                        values: vel_flat,
                        default_value: 0.0,
                    });
                    extra_vti_fields.push(VtiField {
                        name: "pressure_pa".into(),
                        role: "pressure".into(),
                        unit: units::PASCAL.into(),
                        components: 1,
                        values: result.pressure_pa.clone(),
                        default_value: 0.0,
                    });
                }
                CachedSolveField::Cht { result } => {
                    extra_vti_fields.push(VtiField {
                        name: "temperature_k".into(),
                        role: "temperature".into(),
                        unit: units::KELVIN.into(),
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
                        unit: units::METRE_PER_SECOND.into(),
                        components: 3,
                        values: vel_flat,
                        default_value: 0.0,
                    });
                    extra_vti_fields.push(VtiField {
                        name: "pressure_pa".into(),
                        role: "pressure".into(),
                        unit: units::PASCAL.into(),
                        components: 1,
                        values: result.fluid.pressure_pa.clone(),
                        default_value: 0.0,
                    });
                }
            }
        }

        export_study_bundle_with_policy(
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
            ExportPolicy {
                overwrite_existing: overwrite,
            },
        )
    }

    /// The result fields that exist for a solved study, in the order of the capability table
    /// (`blocks_core::result_fields`): no `safety_factor` without a yield strength, one
    /// `mode_shape_<k>` per computed mode, each with its unit, kind, label and value range.
    pub fn result_fields(&self, study_id: &str) -> Result<Vec<ResultFieldInfo>> {
        let (st, grid, field, _summary) = self.solved(study_id)?;
        let material = st.spec.solid_material.as_ref();
        fields::available_names(st.spec.physics, field, material)
            .iter()
            .map(|name| {
                let f = fields::slot_field(st.spec.physics, grid, field, material, name)?;
                let (min, max) = f.range();
                Ok(ResultFieldInfo {
                    components: f.components(),
                    name: f.name,
                    unit: f.unit,
                    kind: f.kind,
                    label: f.label,
                    min,
                    max,
                })
            })
            .collect()
    }

    /// Extract a dense volumetric `f32` field for `blocksd` `mmap` shared-memory transport or
    /// Sprint's WebGPU viewport overlay.
    ///
    /// `field_name` is any name [`Self::result_fields`] lists, `sdf_m`, or `default` (the
    /// study's first field). A vector field has `components == 3`, interleaved `x y z` per
    /// voxel, in the same x-fastest voxel order as a scalar. A field the study does not have
    /// is `InvalidParameter` with the reason.
    pub fn extract_field_f32(&self, study_id: &str, field_name: &str) -> Result<FieldBuffer> {
        let (st, grid, field, _summary) = self.solved(study_id)?;
        let material = st.spec.solid_material.as_ref();

        let nx = grid.brick_dims[0] as usize * BRICK_DIM;
        let ny = grid.brick_dims[1] as usize * BRICK_DIM;
        let nz = grid.brick_dims[2] as usize * BRICK_DIM;

        let resolved = if field_name == "default" {
            fields::available_names(st.spec.physics, field, material)
                .into_iter()
                .next()
                .ok_or_else(|| {
                    BlocksError::InvalidParameter(format!("study '{study_id}' has no result field"))
                })?
        } else {
            field_name.to_string()
        };
        let f =
            fields::slot_field(st.spec.physics, grid, field, material, &resolved).map_err(|e| {
                match e {
                    BlocksError::InvalidParameter(why) => {
                        BlocksError::InvalidParameter(format!("study '{study_id}': {why}"))
                    }
                    other => other,
                }
            })?;
        let data = fields::scatter(grid, &f, [nx, ny, nz]);
        Ok(FieldBuffer {
            field_name: field_name.into(),
            unit: f.unit.clone(),
            origin_m: grid.origin,
            voxel_size_m: grid.voxel_size,
            dims: [nx as u32, ny as u32, nz as u32],
            components: f.components(),
            data,
        })
    }
}

/// Everything one completed physics solve hands back to `Session::solve`.
struct PhysicsOutcome {
    estimates: EstimateScalars,
    hotspots: Vec<Hotspot>,
    confidence: blocks_core::ConfidenceReport,
    warm_started: bool,
    backend_used: String,
    field: CachedSolveField,
    fluid_viscosity_ratio: Option<f64>,
    fluid_physical_reynolds: Option<f64>,
    fluid_effective_reynolds: Option<f64>,
    modal_converged: Option<bool>,
    modes: Vec<ModeInfo>,
    modal_confidence: Option<blocks_core::ConfidenceReport>,
}

/// Default analysis box around a body: half the largest body extent (at least four voxels)
/// of clearance on every side and a further full extent on the outlet side for the wake.
fn default_fluid_domain(b: Aabb, h: f32, outlet: DomainFace) -> Aabb {
    let s = b.size();
    let pad = s[0].max(s[1]).max(s[2]).max(4.0 * h);
    let mut min = [
        b.min[0] - 0.5 * pad,
        b.min[1] - 0.5 * pad,
        b.min[2] - 0.5 * pad,
    ];
    let mut max = [
        b.max[0] + 0.5 * pad,
        b.max[1] + 0.5 * pad,
        b.max[2] + 0.5 * pad,
    ];
    if outlet.outward_sign() < 0 {
        min[outlet.axis()] -= pad;
    } else {
        max[outlet.axis()] += pad;
    }
    Aabb::new(min, max)
}

fn gpu_name(gpu: Option<&WgpuBackend>) -> String {
    gpu.map(|g| g.name().to_string())
        .unwrap_or_else(|| CPU_BACKEND.into())
}

fn missing_material(physics: Physics, which: &str) -> BlocksError {
    BlocksError::InvalidParameter(format!("{physics:?} study has no {which}"))
}

/// Number of voxel slots of the brick-rounded box of `size` at spacing `h` (as f64 so absurd
/// requests cannot overflow).
/// Bytes a grid slot takes whatever is solved on it.
pub(crate) const SOLID_SLOT_BYTES: usize = GRID_BYTES_PER_SLOT;

fn companion(bytes: usize) -> usize {
    bytes.saturating_mul(COMPANION_SOLVE_NUM) / COMPANION_SOLVE_DEN
}

/// Working memory of a structural solve, on top of the grid.
pub(crate) fn solid_bytes(slots: usize, solid_voxels: usize, modal_modes: usize) -> usize {
    companion(solid_voxels.saturating_mul(SOLID_BYTES_PER_ACTIVE_VOXEL))
        // Voxel von Mises field and the node-to-voxel map(s).
        .saturating_add(slots.saturating_mul(size_of::<f32>() + 2 * 40))
        // Modal subspace (requested modes plus guard vectors): shapes in f32, and the vectors,
        // their K-products and the Ritz K-products in f64, 3 dofs per node; the 2h modal
        // comparison adds one eighth.
        .saturating_add(if modal_modes > 0 {
            companion(
                (modal_modes + 4)
                    .saturating_mul(solid_voxels)
                    .saturating_mul(3 * (4 + 4 + 8 + 8 + 8)),
            )
        } else {
            0
        })
}

/// Working memory of a thermal solve, on top of the grid.
pub(crate) fn thermal_bytes(slots: usize) -> usize {
    companion(slots.saturating_mul(THERMAL_BYTES_PER_SLOT))
}

pub(crate) fn bounding_slots(size: [f32; 3], h: f32, pad_voxels: f64) -> f64 {
    let mut slots = 1.0f64;
    for s in size {
        let voxels = (s.max(0.0) as f64 / h as f64) + 2.0 * pad_voxels;
        slots *= (voxels / BRICK_DIM as f64).ceil().max(1.0) * BRICK_DIM as f64;
    }
    slots
}

#[allow(clippy::too_many_arguments)]
fn solve_physics(
    spec: &StudySpec,
    opts: &SolveOptions,
    grid: &BrickGrid,
    source: &dyn GeometrySource,
    gpu_ref: Option<&WgpuBackend>,
    previous: Option<&CachedSolveField>,
    cancel: Option<&AtomicBool>,
) -> Result<PhysicsOutcome> {
    let solid_mass_kg = spec.solid_material.as_ref().map(|m| {
        let h3 = (grid.voxel_size as f64).powi(3);
        let vol_m3: f64 = grid.vol_frac.iter().map(|&v| v as f64 * h3).sum();
        vol_m3 * m.density_kg_m3
    });
    let warm_allowed = spec.settings.warm_start;

    match spec.physics {
        Physics::SolidMechanics => {
            let mat = spec
                .solid_material
                .as_ref()
                .ok_or_else(|| missing_material(spec.physics, "solid_material"))?;
            let mut prob = StructuralProblem::from_features(grid, mat, &spec.features)?;
            prob.relative_tolerance = spec.settings.relative_tolerance;
            prob.max_iterations = spec.settings.max_iterations;

            // Free vibration needs supports and mass only. With modal modes requested and
            // nothing loading the model there is no static problem to solve.
            let has_load = prob.bcs.iter().any(|bc| match *bc {
                StructuralBc::Force { .. }
                | StructuralBc::Pressure { .. }
                | StructuralBc::Traction { .. }
                | StructuralBc::Gravity { .. } => true,
                StructuralBc::Displacement { ux, uy, uz, .. } => {
                    [ux, uy, uz].iter().flatten().any(|&v| v != 0.0)
                }
                StructuralBc::Fixed { .. } | StructuralBc::Symmetry { .. } => false,
            });
            if !has_load && opts.modal_modes > 0 {
                let stage = modal_stage(grid, source, &prob, opts.modal_modes, cancel)?;
                let estimates = EstimateScalars {
                    mass_kg: solid_mass_kg,
                    modal_frequencies_hz: stage.modes.iter().map(|m| m.frequency_hz).collect(),
                    solve_time_ms: Some(stage.modal.solve_time_ms),
                    ..Default::default()
                };
                let modal_map = NodalVoxelMap::build(grid, &stage.modal.node_grid_coords);
                return Ok(PhysicsOutcome {
                    estimates,
                    hotspots: Vec::new(),
                    confidence: stage.confidence.clone(),
                    warm_started: false,
                    backend_used: CPU_BACKEND.to_string(),
                    modal_converged: Some(stage.modal.converged),
                    modes: stage.modes,
                    modal_confidence: Some(stage.confidence),
                    field: CachedSolveField::Modal {
                        modal: stage.modal,
                        modal_map,
                    },
                    fluid_viscosity_ratio: None,
                    fluid_physical_reynolds: None,
                    fluid_effective_reynolds: None,
                });
            }

            let warm_guess = match previous {
                Some(CachedSolveField::Solid { result, .. }) if warm_allowed => {
                    Some(result.nodal_displacement_m.as_slice())
                }
                _ => None,
            };
            // The structural GMG only uses the GPU operator when the GPU is explicitly
            // requested (the f32 Metal operator is not accurate enough for slender parts).
            let struct_gpu = match spec.settings.backend {
                BackendPreference::Gpu => gpu_ref,
                _ => None,
            };
            let advanced = opts.enable_agfem || opts.enable_sbm;
            let sbm_src = opts.enable_sbm.then_some(source);
            let sbm_passes = if opts.enable_sbm { 2 } else { 0 };
            let mut res = if advanced {
                AgfemStructuralSolver::solve_cancellable(grid, &prob, sbm_src, sbm_passes, cancel)?
                    .0
            } else {
                StructuralSolver::solve_cancellable(grid, &prob, warm_guess, struct_gpu, cancel)?
            };
            let backend_used = if advanced {
                CPU_BACKEND.to_string()
            } else {
                gpu_name(struct_gpu)
            };
            let warm_started = res.warm_start_used;
            let mut flags: Vec<PhysicsFlag> = Vec::new();

            // Real 2h comparison solve (N-1b / N-2). No estimate is ever invented: if the 2h
            // solve cannot be done the report stays `not_estimated` and says why.
            if res.converged {
                let est = blocks_core::progress::scoped_stage("error_estimate", || {
                    if advanced {
                        two_level_structural_estimate_with(
                            source,
                            grid,
                            &prob,
                            &res,
                            cancel,
                            &|g, _| {
                                AgfemStructuralSolver::solve_cancellable(
                                    g, &prob, sbm_src, sbm_passes, cancel,
                                )
                                .map(|r| r.0)
                            },
                        )
                    } else {
                        two_level_structural_estimate(source, grid, &prob, &res, cancel)
                    }
                });
                match est {
                    Ok(e) => res.confidence.estimated_uncertainty = e.uncertainty(),
                    Err(e) if is_cancelled(&e) => return Err(e),
                    Err(e) => flags.push(PhysicsFlag::warning(
                        "error_estimate_unavailable",
                        format!("The 2h comparison solve could not be completed, so no discretisation error estimate is reported: {e}"),
                    )),
                }
            }

            // Optional 2-level `h -> h/2` local patch refinement on the top-N hotspots.
            if opts.refine_hotspots > 0 {
                let count = opts.refine_hotspots.min(res.hotspots.len());
                let mut refined_peak = res.peak_von_mises_pa;
                let mut max_delta_pct = 0.0f32;
                let mut succeeded = 0usize;
                let mut failures: Vec<String> = Vec::new();
                if count == 0 {
                    failures.push("the solve produced no hotspot to refine".into());
                }
                for hi in 0..count {
                    match blocks_core::progress::scoped_stage("patch_refinement", || {
                        LocalPatchRefiner::refine_hotspot_cancellable(
                            grid, source, &prob, &res, hi, 6.0, struct_gpu, cancel,
                        )
                    }) {
                        Ok(patch) => {
                            refined_peak = refined_peak.max(patch.fine_peak_vm_pa);
                            max_delta_pct = max_delta_pct.max(patch.stress_delta_pct);
                            res.hotspots[hi] = patch.refined_hotspot;
                            res.solve_time_ms += patch.solve_time_ms;
                            succeeded += 1;
                        }
                        Err(e) if is_cancelled(&e) => return Err(e),
                        Err(e) => failures.push(format!("hotspot {}: {e}", hi + 1)),
                    }
                }
                if succeeded > 0 {
                    res.peak_von_mises_pa = refined_peak;
                    res.min_safety_factor = prob
                        .yield_strength_pa
                        .filter(|_| refined_peak > 1.0)
                        .map(|y| y / refined_peak);
                    res.confidence.estimated_uncertainty.peak_gradient_pct = Some(max_delta_pct);
                    res.confidence.estimated_uncertainty.method = METHOD_PATCH_REFINEMENT.into();
                }
                if !failures.is_empty() {
                    flags.push(PhysicsFlag::warning(
                        "patch_refinement_failed",
                        format!(
                            "{} of {} requested hotspot refinements did not complete; those hotspots carry unrefined h-level values. {}",
                            failures.len().max(opts.refine_hotspots - succeeded),
                            opts.refine_hotspots,
                            failures.join("; ")
                        ),
                    ));
                }
            }

            let modal_stage_out = if opts.modal_modes > 0 {
                let stage = modal_stage(grid, source, &prob, opts.modal_modes, cancel)?;
                if !stage.modal.converged {
                    flags.push(PhysicsFlag::warning(
                        "modal_unconverged",
                        format!(
                            "{} The static result is not affected; see modal_confidence for the frequencies.",
                            unconverged_modes_message(&stage.modes)
                        ),
                    ));
                }
                Some(stage)
            } else {
                None
            };
            res.confidence.physics_flags.extend(flags);
            res.confidence.regrade();
            let (modal, modes, modal_confidence) = match modal_stage_out {
                Some(s) => (Some(s.modal), s.modes, Some(s.confidence)),
                None => (None, Vec::new(), None),
            };

            // The voxel field shown, probed and exported is the recovered nodal stress (the
            // field the peak and the hotspots come from), not the raw element-centre values.
            let voxel_map = NodalVoxelMap::build(grid, &res.node_grid_coords);
            check_len(
                "recovered nodal von Mises field",
                res.nodal_von_mises_pa.len(),
                res.node_grid_coords.len(),
            )?;
            let voxel_vm_pa: Vec<f32> = voxel_map
                .scalar(&res.nodal_von_mises_pa, true)
                .into_iter()
                .map(|v| v.unwrap_or(0.0))
                .collect();
            let modal_map = modal
                .as_ref()
                .filter(|m| m.node_grid_coords != res.node_grid_coords)
                .map(|m| NodalVoxelMap::build(grid, &m.node_grid_coords));

            let estimates = EstimateScalars {
                max_displacement_m: Some(res.max_displacement_m),
                peak_von_mises_pa: Some(res.peak_von_mises_pa),
                min_safety_factor: res.min_safety_factor,
                mass_kg: solid_mass_kg,
                modal_frequencies_hz: modes.iter().map(|m| m.frequency_hz).collect(),
                solve_time_ms: Some(res.solve_time_ms),
                ..Default::default()
            };
            Ok(PhysicsOutcome {
                estimates,
                hotspots: res.hotspots.clone(),
                confidence: res.confidence.clone(),
                warm_started,
                backend_used,
                modal_converged: modal.as_ref().map(|m| m.converged),
                modes,
                modal_confidence,
                field: CachedSolveField::Solid {
                    result: res,
                    modal,
                    voxel_vm_pa,
                    voxel_map,
                    modal_map,
                },
                fluid_viscosity_ratio: None,
                fluid_physical_reynolds: None,
                fluid_effective_reynolds: None,
            })
        }
        Physics::HeatTransfer => {
            let mat = spec
                .solid_material
                .as_ref()
                .ok_or_else(|| missing_material(spec.physics, "solid_material"))?;
            let mut prob = ThermalProblem::from_features(grid, mat, &spec.features)?;
            prob.relative_tolerance = spec.settings.relative_tolerance.min(1e-4);
            prob.max_iterations = spec.settings.max_iterations;

            let warm_guess = match previous {
                Some(CachedSolveField::Thermal { result })
                    if warm_allowed && result.temperature_k.len() == grid.total_voxel_slots() =>
                {
                    Some(result.temperature_k.as_slice())
                }
                _ => None,
            };
            let mut res = if opts.enable_sbm {
                SbmThermalSolver::solve_cancellable(grid, &prob, 4, gpu_ref, cancel)?
            } else {
                ThermalSolver::solve_cancellable(grid, &prob, warm_guess, None, gpu_ref, cancel)?
            };
            // The SBM solver has no GPU path; the GMG solver uses the GPU operator when given.
            let backend_used = if opts.enable_sbm {
                CPU_BACKEND.to_string()
            } else {
                gpu_name(gpu_ref)
            };

            if res.converged {
                let est = blocks_core::progress::scoped_stage("error_estimate", || {
                    if opts.enable_sbm {
                        two_level_thermal_estimate_with(
                            source,
                            grid,
                            &prob,
                            &res,
                            cancel,
                            &|g, _| SbmThermalSolver::solve_cancellable(g, &prob, 4, None, cancel),
                        )
                    } else {
                        two_level_thermal_estimate(source, grid, &prob, &res, cancel)
                    }
                });
                match est {
                    Ok(e) => res.confidence.estimated_uncertainty = e.uncertainty(),
                    Err(e) if is_cancelled(&e) => return Err(e),
                    Err(e) => res.confidence.physics_flags.push(PhysicsFlag::warning(
                        "error_estimate_unavailable",
                        format!("The 2h comparison solve could not be completed, so no discretisation error estimate is reported: {e}"),
                    )),
                }
                res.confidence.regrade();
            }

            let hotspots = extract_thermal_hotspots(grid, &res.temperature_k, 5);
            let estimates = EstimateScalars {
                mass_kg: solid_mass_kg,
                min_temperature_k: Some(res.min_temp_k),
                max_temperature_k: Some(res.max_temp_k),
                total_heat_flow_w: Some(
                    res.convective_heat_loss_w
                        .max(res.dirichlet_heat_in_w.abs()),
                ),
                solve_time_ms: Some(res.solve_time_ms),
                ..Default::default()
            };
            Ok(PhysicsOutcome {
                estimates,
                hotspots,
                confidence: res.confidence.clone(),
                warm_started: res.warm_start_used,
                backend_used,
                field: CachedSolveField::Thermal { result: res },
                fluid_viscosity_ratio: None,
                fluid_physical_reynolds: None,
                fluid_effective_reynolds: None,
                modal_converged: None,
                modes: Vec::new(),
                modal_confidence: None,
            })
        }
        Physics::FluidFlow => {
            let mat = spec
                .fluid_material
                .as_ref()
                .ok_or_else(|| missing_material(spec.physics, "fluid_material"))?;
            let (prob, mut flags) = fluid_problem_from_features(
                mat,
                &spec.features,
                grid,
                source.bounds(),
                opts.fluid_max_steps,
            )?;

            let warm_pops = match previous {
                Some(CachedSolveField::Fluid { result })
                    if warm_allowed
                        && !opts.fluid_sequenced
                        && result.populations.len() == grid.total_voxel_slots() * 19 =>
                {
                    Some(result.populations.as_slice())
                }
                _ => None,
            };
            // Both paths solve on the caller's `grid`, so every field is indexed by it.
            let mut res = if opts.fluid_sequenced && warm_pops.is_none() {
                let coarse_steps = (prob.config.max_steps / 3).max(200);
                solve_sequenced_on(
                    grid,
                    source,
                    &prob,
                    coarse_steps,
                    gpu_ref,
                    cancel,
                    |_: &FluidFrame| {},
                )?
            } else {
                LbmSolver::solve_streaming(
                    grid,
                    source,
                    &prob,
                    warm_pops,
                    gpu_ref,
                    cancel,
                    &mut |_: &FluidFrame| {},
                )?
            };
            check_fluid_lengths(&res, grid.total_voxel_slots())?;

            let drag_mag = (res.drag_force_n[0].powi(2)
                + res.drag_force_n[1].powi(2)
                + res.drag_force_n[2].powi(2))
            .sqrt();
            // Inlet band minus outlet band on the faces the study names; a flow driven only by
            // a body force has no such pair and is measured between the x faces.
            let open = prob.open_boundaries()?;
            let (inlet_face, outlet_face) = match (open.inlet, open.outlet) {
                (Some((i, _)), Some((o, _))) => (i, o),
                _ => (DomainFace::XMin, DomainFace::XMax),
            };
            let pressure_drop = pressure_drop_pa(grid, &res, inlet_face, outlet_face);
            // Real 2h comparison solve for the pressure drop. No estimate is ever invented:
            // if the 2h run cannot be done the report stays `not_estimated` and says why.
            if res.steady && pressure_drop.is_some() && open.inlet.is_some() {
                match blocks_core::progress::scoped_stage("error_estimate", || {
                    two_grid_pressure_drop_estimate(
                        source,
                        grid,
                        &prob,
                        &res,
                        inlet_face,
                        outlet_face,
                        gpu_ref,
                        cancel,
                    )
                }) {
                    Ok(e) => res.confidence.estimated_uncertainty = e.uncertainty(),
                    Err(e) if is_cancelled(&e) => return Err(e),
                    Err(e @ BlocksError::GpuUnavailable(_)) => return Err(e),
                    Err(e) => flags.push(PhysicsFlag::warning(
                        "error_estimate_unavailable",
                        format!("The 2h comparison solve could not be completed, so no discretisation error estimate is reported for the pressure drop: {e}"),
                    )),
                }
            }
            if pressure_drop.is_none() {
                flags.push(PhysicsFlag::warning(
                    "pressure_drop_unavailable",
                    "No fluid voxels were found in both the inlet and the outlet band; no pressure drop is reported.",
                ));
            }
            res.confidence.physics_flags.extend(flags);
            res.confidence.regrade();

            let hotspots = extract_fluid_hotspots(grid, &res, 5);
            let estimates = EstimateScalars {
                pressure_drop_pa: pressure_drop,
                drag_force_n: Some(drag_mag),
                max_velocity_m_s: Some(res.max_velocity_m_s),
                max_mach: Some(res.max_mach),
                solve_time_ms: Some(res.solve_time_ms),
                ..Default::default()
            };
            Ok(PhysicsOutcome {
                estimates,
                hotspots,
                confidence: res.confidence.clone(),
                // Grid sequencing seeds the fine stage from its own 2h washout; only reuse of
                // the previous solution counts as a warm start.
                warm_started: warm_pops.is_some() && res.warm_start_used,
                backend_used: gpu_name(gpu_ref),
                fluid_viscosity_ratio: Some(res.viscosity_ratio),
                fluid_physical_reynolds: res.physical_reynolds,
                fluid_effective_reynolds: res.effective_reynolds,
                modal_converged: None,
                modes: Vec::new(),
                modal_confidence: None,
                field: CachedSolveField::Fluid { result: res },
            })
        }
        Physics::ConjugateHeatTransfer => {
            let solid_mat = spec
                .solid_material
                .as_ref()
                .ok_or_else(|| missing_material(spec.physics, "solid_material"))?;
            let fluid_mat = spec
                .fluid_material
                .as_ref()
                .ok_or_else(|| missing_material(spec.physics, "fluid_material"))?;
            let (mut cht_prob, flags) = cht_problem_from_features(
                grid,
                solid_mat,
                fluid_mat,
                &spec.features,
                source.bounds(),
                opts.fluid_max_steps,
            )?;
            cht_prob.fluid_sequenced = opts.fluid_sequenced;

            let warm_pops = match previous {
                Some(CachedSolveField::Cht { result })
                    if warm_allowed
                        && !opts.fluid_sequenced
                        && result.fluid.populations.len() == grid.total_voxel_slots() * 19 =>
                {
                    Some(result.fluid.populations.as_slice())
                }
                _ => None,
            };
            let mut res = ChtSolver::solve(grid, source, &cht_prob, warm_pops, gpu_ref, cancel)?;
            let pressure_drop_known = !res
                .confidence
                .physics_flags
                .iter()
                .any(|f| f.code == "cht_pressure_drop_unavailable");
            let mut flags = flags;
            // Real 2h comparison of the coupled solve. No estimate is ever invented: if the 2h
            // run cannot be done the report stays `not_estimated` and says why.
            if res.fluid.steady && res.energy_converged {
                match blocks_core::progress::scoped_stage("error_estimate", || {
                    two_grid_cht_estimate(source, grid, &cht_prob, &res, gpu_ref, cancel)
                }) {
                    Ok(e) => res.confidence.estimated_uncertainty = e.uncertainty(),
                    Err(e) if is_cancelled(&e) => return Err(e),
                    Err(e @ BlocksError::GpuUnavailable(_)) => return Err(e),
                    Err(e) => flags.push(PhysicsFlag::warning(
                        "error_estimate_unavailable",
                        format!("The 2h comparison solve could not be completed, so no discretisation error estimate is reported: {e}"),
                    )),
                }
            }
            res.confidence.physics_flags.extend(flags);
            res.confidence.regrade();

            let hotspots = extract_thermal_hotspots(grid, &res.temperature_k, 5);
            let drag_mag = (res.fluid.drag_force_n[0].powi(2)
                + res.fluid.drag_force_n[1].powi(2)
                + res.fluid.drag_force_n[2].powi(2))
            .sqrt();
            let estimates = EstimateScalars {
                mass_kg: solid_mass_kg,
                min_temperature_k: Some(res.solid_min_temp_k),
                max_temperature_k: Some(res.solid_max_temp_k),
                total_heat_flow_w: Some(res.total_heat_in_w),
                pressure_drop_pa: pressure_drop_known.then_some(res.pressure_drop_pa),
                drag_force_n: Some(drag_mag),
                max_velocity_m_s: Some(res.fluid.max_velocity_m_s),
                max_mach: Some(res.fluid.max_mach),
                solve_time_ms: Some(res.total_time_ms),
                ..Default::default()
            };
            // The LBM stage runs on the GPU when one is given; the energy solve is always CPU.
            let backend_used = match gpu_ref {
                Some(g) => format!("{} (flow) + {CPU_BACKEND} (energy)", g.name()),
                None => CPU_BACKEND.to_string(),
            };
            Ok(PhysicsOutcome {
                estimates,
                hotspots,
                confidence: res.confidence.clone(),
                warm_started: warm_pops.is_some() && res.fluid.warm_start_used,
                backend_used,
                fluid_viscosity_ratio: Some(res.fluid.viscosity_ratio),
                fluid_physical_reynolds: res.fluid.physical_reynolds,
                fluid_effective_reynolds: res.fluid.effective_reynolds,
                modal_converged: None,
                modes: Vec::new(),
                modal_confidence: None,
                field: CachedSolveField::Cht { result: res },
            })
        }
    }
}

/// What the modal stage of a solve produced.
struct ModalStage {
    modal: ModalResult,
    modes: Vec<ModeInfo>,
    /// Confidence in the frequencies, from the per-mode residuals and the 2h comparison.
    confidence: blocks_core::ConfidenceReport,
}

fn unconverged_modes_message(modes: &[ModeInfo]) -> String {
    let list: Vec<String> = modes
        .iter()
        .filter(|m| !m.converged)
        .map(|m| match m.residual {
            Some(r) => format!("mode {} (residual {r:.1e})", m.index),
            None => format!("mode {} (residual not measured)", m.index),
        })
        .collect();
    format!(
        "{} of {} natural frequencies did not converge: {}. Their values are not solutions of the model.",
        list.len(),
        modes.len(),
        list.join(", ")
    )
}

/// Modal solve plus its own evidence: every mode's residual and verdict, and the change of
/// each frequency between the 2h and the h grid. Nothing is estimated that was not computed.
fn modal_stage(
    grid: &BrickGrid,
    source: &dyn GeometrySource,
    prob: &StructuralProblem,
    n_modes: usize,
    cancel: Option<&AtomicBool>,
) -> Result<ModalStage> {
    let modal = blocks_core::progress::scoped_stage("modal", || {
        ModalSolver::solve_cancellable(grid, prob, n_modes, None, cancel)
    })?;
    let mut modes: Vec<ModeInfo> = modal
        .modes
        .iter()
        .map(|m| ModeInfo {
            index: m.mode_number,
            frequency_hz: m.frequency_hz,
            converged: m.converged,
            residual: m.residual.is_finite().then_some(m.residual),
            mesh_change_pct: None,
        })
        .collect();
    let mut flags = Vec::new();
    let mut uncertainty = blocks_core::EstimatedUncertainty::not_estimated();
    if modal.converged {
        match blocks_core::progress::scoped_stage("modal_error_estimate", || {
            two_level_modal_estimate(source, grid, prob, &modal, cancel)
        }) {
            Ok(e) => {
                for (m, &pct) in modes.iter_mut().zip(&e.frequency_change_pct) {
                    m.mesh_change_pct = Some(pct as f64);
                }
                uncertainty = e.uncertainty();
            }
            Err(e) if is_cancelled(&e) => return Err(e),
            Err(e) => flags.push(PhysicsFlag::warning(
                "error_estimate_unavailable",
                format!("The 2h modal comparison solve could not be completed, so no discretisation error estimate is reported for the frequencies: {e}"),
            )),
        }
    } else {
        flags.push(PhysicsFlag::error(
            "modal_unconverged",
            unconverged_modes_message(&modes),
        ));
    }
    let confidence = blocks_core::ConfidenceReport::from_evidence(
        uncertainty,
        grid.resolution_report(grid.stats.interior_solid_voxels + grid.stats.cut_boundary_voxels),
        flags,
        vec![
            "damping (undamped natural frequencies)".into(),
            "stress stiffening from any static load".into(),
        ],
    );
    Ok(ModalStage {
        modal,
        modes,
        confidence,
    })
}

fn build_geometry_source(
    spec: &GeometrySourceSpec,
) -> Result<(
    Arc<dyn GeometrySource>,
    Option<PathBuf>,
    PartKind,
    Vec<DesignParameter>,
)> {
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
            // Feature scripts run under the same size limits and operation budget as the
            // geometry script, and their text is part of the model's content hash.
            for (idx, f) in features.iter().enumerate() {
                let region = FeatureRegion {
                    id: (idx + 1) as u16,
                    name: f.name.clone(),
                    entity_ref: f.entity_ref.clone(),
                };
                src = src.with_feature_sdf(FeatureSdf::from_rhai(region, &f.script)?);
            }
            Ok((Arc::new(src), None, PartKind::Implicit, Vec::new()))
        }
        GeometrySourceSpec::StlFile { path, unit_scale } => {
            // Mesh files carry no face names; the bounding-box faces are selectable instead.
            let m = MeshSource::from_stl_file(path, *unit_scale)?.with_bbox_face_selectors()?;
            Ok((
                Arc::new(m),
                Some(path.clone()),
                PartKind::Combined,
                Vec::new(),
            ))
        }
        GeometrySourceSpec::ThreeMfFile { path } => {
            let m = MeshSource::from_3mf_file(path)?.with_bbox_face_selectors()?;
            Ok((
                Arc::new(m),
                Some(path.clone()),
                PartKind::Combined,
                Vec::new(),
            ))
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

const DOMAIN_FACE_NAMES: &str = "x_min, x_max, y_min, y_max, z_min, z_max";

/// Parse a domain-face name. Unknown names are an error (N-6): they used to fall back to
/// `x_min`, silently moving a boundary condition onto the inlet face.
fn parse_domain_face(name: &str) -> Result<DomainFace> {
    match name.trim().to_ascii_lowercase().as_str() {
        "x_min" | "xmin" | "-x" | "inlet" => Ok(DomainFace::XMin),
        "x_max" | "xmax" | "+x" | "outlet" => Ok(DomainFace::XMax),
        "y_min" | "ymin" | "-y" => Ok(DomainFace::YMin),
        "y_max" | "ymax" | "+y" => Ok(DomainFace::YMax),
        "z_min" | "zmin" | "-z" => Ok(DomainFace::ZMin),
        "z_max" | "zmax" | "+z" => Ok(DomainFace::ZMax),
        _ => Err(BlocksError::InvalidParameter(format!(
            "unknown domain face '{name}' (expected one of: {DOMAIN_FACE_NAMES})"
        ))),
    }
}

fn inward_normal(face: DomainFace) -> [f64; 3] {
    match face {
        DomainFace::XMin => [1.0, 0.0, 0.0],
        DomainFace::XMax => [-1.0, 0.0, 0.0],
        DomainFace::YMin => [0.0, 1.0, 0.0],
        DomainFace::YMax => [0.0, -1.0, 0.0],
        DomainFace::ZMin => [0.0, 0.0, 1.0],
        DomainFace::ZMax => [0.0, 0.0, -1.0],
    }
}

/// The single domain face an inlet/outlet feature names. No face is assumed.
fn single_face_target(f: &blocks_core::Feature) -> Result<DomainFace> {
    match f.targets.as_slice() {
        [one] => parse_domain_face(one),
        other => Err(BlocksError::InvalidParameter(format!(
            "feature '{}' ({:?}) must name exactly one domain face, got {}",
            f.id,
            f.feature_type,
            other.len()
        ))),
    }
}

/// Translate fluid features into a `FluidProblem`. Nothing is defaulted (N-15): the inlet
/// speed, the outlet pressure, the faces and the viscosity must all be given. Returns the
/// problem and the flags describing modelling decisions taken here (step budget).
fn fluid_problem_from_features(
    material: &blocks_core::Material,
    features: &[blocks_core::Feature],
    grid: &BrickGrid,
    body_bounds: Aabb,
    max_steps_override: Option<usize>,
) -> Result<(FluidProblem, Vec<PhysicsFlag>)> {
    let dx = grid.voxel_size as f64;
    let mut bcs = Vec::new();
    let mut inlet_speed: Option<f64> = None;
    let mut body_accel: Option<[f64; 3]> = None;

    for f in features {
        match f.feature_type {
            FeatureType::VelocityInlet => {
                let face = single_face_target(f)?;
                // `U` is the speed along the inward face normal; `x`/`y`/`z` are components.
                let n = inward_normal(face);
                let u_n = f.values.get("U").copied().unwrap_or(0.0);
                let mut v = [n[0] * u_n, n[1] * u_n, n[2] * u_n];
                for (a, key) in ["x", "y", "z"].iter().enumerate() {
                    if let Some(&c) = f.values.get(*key) {
                        v[a] += c;
                    }
                }
                let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if !(speed.is_finite() && speed > 0.0) {
                    return Err(BlocksError::InvalidParameter(format!(
                        "velocity inlet '{}' needs a non-zero speed ('U' along the face normal or 'x'/'y'/'z' components); none is assumed",
                        f.id
                    )));
                }
                if inlet_speed.replace(speed).is_some() {
                    return Err(BlocksError::InvalidParameter(
                        "more than one velocity inlet given; exactly one is supported".into(),
                    ));
                }
                bcs.push(FluidBc::VelocityInlet {
                    face,
                    velocity_m_s: [v[0] as f32, v[1] as f32, v[2] as f32],
                });
            }
            FeatureType::PressureOutlet => {
                let face = single_face_target(f)?;
                let p = *f.values.get("p").ok_or_else(|| {
                    BlocksError::InvalidParameter(format!(
                        "pressure outlet '{}' is missing the gauge pressure 'p' [Pa]; none is assumed",
                        f.id
                    ))
                })?;
                bcs.push(FluidBc::PressureOutlet {
                    face,
                    pressure_pa: p as f32,
                });
            }
            FeatureType::Symmetry => {
                return Err(BlocksError::UnsupportedFeature {
                    physics: "fluid_flow".into(),
                    feature: "symmetry (free-slip) on a fluid domain face is not yet supported; it would silently behave as a no-slip wall".into(),
                });
            }
            FeatureType::BodyForce => {
                if !["fx", "fy", "fz"].iter().any(|k| f.values.contains_key(*k)) {
                    return Err(BlocksError::InvalidParameter(format!(
                        "body force '{}' needs at least one of fx/fy/fz [N/m^3]",
                        f.id
                    )));
                }
                if body_accel.is_some() {
                    return Err(BlocksError::InvalidParameter(
                        "more than one body force given; combine them into one feature".into(),
                    ));
                }
                let c = |k: &str| f.values.get(k).copied().unwrap_or(0.0) / material.density_kg_m3;
                body_accel = Some([c("fx"), c("fy"), c("fz")]);
            }
            // Solid surfaces and the lateral domain faces are no-slip walls by construction.
            FeatureType::Wall => {}
            other => {
                return Err(BlocksError::UnsupportedFeature {
                    physics: "fluid_flow".into(),
                    feature: format!("{other:?}"),
                });
            }
        }
    }

    let u_char = inlet_speed.ok_or_else(|| {
        BlocksError::IllPosed(
            "a fluid study needs a velocity inlet; no inlet speed is assumed".into(),
        )
    })?;
    let nu_phys = material.kinematic_viscosity_m2_s().ok_or_else(|| {
        BlocksError::InvalidParameter(format!(
            "fluid material '{}' is missing dynamic_viscosity_pa_s; no viscosity is assumed",
            material.name
        ))
    })?;
    // Coarse-grid stabilising floor: keep the cell Reynolds number <= MAX_CELL_REYNOLDS. When it
    // engages the solver reports nu_eff/nu_phys, the effective Reynolds number and a Warning.
    let nu_eff = nu_phys.max(u_char * dx / MAX_CELL_REYNOLDS);
    let cfg = LbmConfig::for_characteristic_velocity(nu_eff, dx, u_char, 0.10);
    let mut prob = FluidProblem::new(material, bcs, cfg)?;
    if nu_eff > nu_phys {
        prob = prob.with_effective_viscosity(nu_eff);
    }
    if let Some(a) = body_accel {
        prob = prob.with_body_accel(a);
    }
    let open = prob.open_boundaries()?;
    let stream_axis = open.inlet.map_or(0, |(face, _)| face.axis());
    // Reynolds length scale: the larger cross-stream extent of the body.
    let bs = body_bounds.size();
    let l_char = bs[(stream_axis + 1) % 3].max(bs[(stream_axis + 2) % 3]) as f64;
    if l_char.is_finite() && l_char > 0.0 {
        prob = prob.with_reynolds_scales(u_char, l_char);
    }

    // Step budget from the flow-through time of the actual (brick-rounded) domain (N-5).
    let mut flags = Vec::new();
    // Streamwise path: the domain extent along the inlet normal, plus the extent along the
    // outlet normal when the flow turns a corner.
    let extent = |axis: usize| grid.brick_dims[axis] as f64 * BRICK_DIM as f64 * dx;
    let domain_length_m = match open.outlet {
        Some((face, _)) if face.axis() != stream_axis => extent(stream_axis) + extent(face.axis()),
        _ => extent(stream_axis),
    };
    let needed = prob.flow_through_steps(dx, domain_length_m, u_char, LBM_FLOW_THROUGH_PASSES);
    let max_steps = match max_steps_override {
        Some(0) => {
            return Err(BlocksError::InvalidParameter(
                "fluid_max_steps must be >= 1".into(),
            ));
        }
        Some(steps) => {
            if steps < needed {
                flags.push(PhysicsFlag::info(
                    "lbm_step_budget_user_limited",
                    format!(
                        "fluid_max_steps = {steps} is below the {needed} steps of {LBM_FLOW_THROUGH_PASSES} flow-through times; steadiness is reported separately."
                    ),
                ));
            }
            steps
        }
        None if needed > MAX_AUTO_LBM_STEPS => {
            flags.push(PhysicsFlag::warning(
                "lbm_step_budget_truncated",
                format!(
                    "{LBM_FLOW_THROUGH_PASSES} flow-through times need {needed} LBM steps; the automatic budget stops at {MAX_AUTO_LBM_STEPS}. Pass fluid_max_steps to run longer."
                ),
            ));
            MAX_AUTO_LBM_STEPS
        }
        None => needed,
    };
    prob.config.max_steps = max_steps;
    prob.config.check_interval = (max_steps / 4).clamp(1, 200);
    Ok((prob, flags))
}

enum ChtTarget {
    Region(u16),
    Face(DomainFace),
}

fn cht_problem_from_features(
    grid: &BrickGrid,
    solid_material: &blocks_core::Material,
    fluid_material: &blocks_core::Material,
    features: &[blocks_core::Feature],
    body_bounds: Aabb,
    max_steps_override: Option<usize>,
) -> Result<(ChtProblem, Vec<PhysicsFlag>)> {
    let mut fluid_feats = Vec::new();
    let mut thermal_bcs = Vec::new();
    let mut inlet_temp_k: Option<f64> = None;

    let mut name_to_id: HashMap<&str, u16> = HashMap::new();
    for r in &grid.regions {
        name_to_id.insert(r.name.as_str(), r.id);
        if let Some(eref) = &r.entity_ref {
            name_to_id.insert(eref.as_str(), r.id);
        }
    }
    // A target is a geometry region first, a domain face second, and otherwise an error: it
    // used to be applied to `x_min` when it matched nothing.
    let resolve = |feature_id: &str, target: &str| -> Result<ChtTarget> {
        if let Some(&rid) = name_to_id.get(target) {
            return Ok(ChtTarget::Region(rid));
        }
        parse_domain_face(target).map(ChtTarget::Face).map_err(|_| {
            BlocksError::InvalidParameter(format!(
                "feature '{feature_id}': target '{target}' matches neither a geometry region nor a domain face ({DOMAIN_FACE_NAMES})"
            ))
        })
    };
    let need_targets = |f: &blocks_core::Feature| -> Result<()> {
        if f.targets.is_empty() {
            Err(BlocksError::InvalidParameter(format!(
                "feature '{}' ({:?}) names no target region or face",
                f.id, f.feature_type
            )))
        } else {
            Ok(())
        }
    };

    for f in features {
        match f.feature_type {
            FeatureType::VelocityInlet => {
                let face = single_face_target(f)?;
                let t_in = *f.values.get("T").ok_or_else(|| {
                    BlocksError::InvalidParameter(format!(
                        "velocity inlet '{}' of a conjugate-heat-transfer study is missing the inlet temperature 'T' [K]; none is assumed",
                        f.id
                    ))
                })?;
                if inlet_temp_k.replace(t_in).is_some() {
                    return Err(BlocksError::InvalidParameter(
                        "more than one velocity inlet given; exactly one is supported".into(),
                    ));
                }
                thermal_bcs.push(ChtThermalBc::InletTemperature { face, temp_k: t_in });
                // The fluid translation does not know the thermal key.
                let mut ff = f.clone();
                ff.values.remove("T");
                fluid_feats.push(ff);
            }
            FeatureType::PressureOutlet => {
                thermal_bcs.push(ChtThermalBc::Outlet {
                    face: single_face_target(f)?,
                });
                fluid_feats.push(f.clone());
            }
            FeatureType::Symmetry | FeatureType::BodyForce | FeatureType::Wall => {
                fluid_feats.push(f.clone());
            }
            FeatureType::Temperature => {
                need_targets(f)?;
                let temp_k = *f.values.get("T").ok_or_else(|| {
                    BlocksError::InvalidParameter(format!(
                        "temperature feature '{}' missing 'T'",
                        f.id
                    ))
                })?;
                for t in &f.targets {
                    thermal_bcs.push(match resolve(&f.id, t)? {
                        ChtTarget::Region(region_id) => {
                            ChtThermalBc::RegionTemperature { region_id, temp_k }
                        }
                        ChtTarget::Face(face) => {
                            ChtThermalBc::SolidFaceTemperature { face, temp_k }
                        }
                    });
                }
            }
            FeatureType::HeatFlux => {
                need_targets(f)?;
                if let Some(&power_w) = f.values.get("Q") {
                    // Total power is distributed over the solid voxels on a domain face.
                    for t in &f.targets {
                        let face = parse_domain_face(t).map_err(|_| {
                            BlocksError::InvalidParameter(format!(
                                "feature '{}': total power 'Q' [W] can only be applied on a domain face ({DOMAIN_FACE_NAMES}), got '{t}'; use flux 'q' [W/m^2] for a geometry region",
                                f.id
                            ))
                        })?;
                        thermal_bcs.push(ChtThermalBc::SolidFacePower { face, power_w });
                    }
                } else {
                    let q = *f.values.get("q").ok_or_else(|| {
                        BlocksError::InvalidParameter(format!(
                            "heat_flux feature '{}' missing 'q' [W/m^2] or 'Q' [W]",
                            f.id
                        ))
                    })?;
                    for t in &f.targets {
                        thermal_bcs.push(match resolve(&f.id, t)? {
                            ChtTarget::Region(region_id) => ChtThermalBc::RegionHeatFlux {
                                region_id,
                                q_w_m2: q,
                            },
                            ChtTarget::Face(face) => {
                                ChtThermalBc::SolidFaceHeatFlux { face, q_w_m2: q }
                            }
                        });
                    }
                }
            }
            FeatureType::HeatGeneration => {
                let q = *f.values.get("q").ok_or_else(|| {
                    BlocksError::InvalidParameter(format!(
                        "heat_generation feature '{}' missing 'q'",
                        f.id
                    ))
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

    let (fluid_prob, flags) = fluid_problem_from_features(
        fluid_material,
        &fluid_feats,
        grid,
        body_bounds,
        max_steps_override,
    )?;
    let t_ref_k = inlet_temp_k.ok_or_else(|| {
        BlocksError::IllPosed(
            "a conjugate-heat-transfer study needs a velocity inlet with temperature 'T'".into(),
        )
    })?;
    let prob = ChtProblem::new(
        solid_material,
        fluid_material,
        fluid_prob,
        t_ref_k,
        thermal_bcs,
    )?;
    Ok((prob, flags))
}

/// Open area of a domain face on the solved grid [m^2]: the fluid voxels in the outermost
/// layer (`solid == false`) or the solid ones (`solid == true`).
fn domain_face_area_m2(grid: &BrickGrid, face: DomainFace, solid: bool) -> f64 {
    let axis = face.axis();
    let last = grid.brick_dims[axis] as usize * BRICK_DIM - 1;
    let want = if face.outward_sign() < 0 { 0 } else { last };
    let mut count = 0usize;
    for (b, coord) in grid.brick_coords.iter().enumerate() {
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let l = [lx, ly, lz];
                    if coord[axis] as usize * BRICK_DIM + l[axis] != want {
                        continue;
                    }
                    let idx = b * BRICK_VOL + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    if (grid.phi[idx] <= 0.0) == solid {
                        count += 1;
                    }
                }
            }
        }
    }
    count as f64 * (grid.voxel_size as f64).powi(2)
}

/// Every feature of the study as it was applied on `grid`: each value with the SI unit it was
/// read in, each target with what it resolved to and the surface area it covers there.
fn interpret_features(spec: &StudySpec, grid: &BrickGrid) -> Result<Vec<InterpretedFeature>> {
    let has_fluid_domain = matches!(grid.mode, DomainMode::SolidAndFluid { .. });
    spec.features
        .iter()
        .map(|f| {
            let rule_target = f.target_kind(spec.physics)?;
            // Boundary conditions on the flow act on the open (fluid) part of a domain face,
            // thermal ones on the solid cross-section that meets it.
            let on_fluid = matches!(
                f.feature_type,
                FeatureType::VelocityInlet | FeatureType::PressureOutlet | FeatureType::Symmetry
            );
            let targets: Vec<InterpretedTarget> = f
                .targets
                .iter()
                .map(|name| {
                    let region = grid.regions.iter().find(|r| {
                        r.name == *name || r.entity_ref.as_deref() == Some(name.as_str())
                    });
                    if let (Some(r), true) = (region, rule_target != FeatureTarget::DomainFace) {
                        return InterpretedTarget {
                            name: name.clone(),
                            kind: FeatureTarget::Region,
                            region_id: Some(r.id),
                            area_m2: Some(grid.region_surface_area(r.id)),
                        };
                    }
                    match parse_domain_face(name) {
                        Ok(face) if has_fluid_domain && rule_target != FeatureTarget::None => {
                            InterpretedTarget {
                                name: name.clone(),
                                kind: FeatureTarget::DomainFace,
                                region_id: None,
                                area_m2: Some(domain_face_area_m2(grid, face, !on_fluid)),
                            }
                        }
                        // Not resolvable here: the solver has already accepted or refused
                        // the feature; nothing is made up for it.
                        _ => InterpretedTarget {
                            name: name.clone(),
                            kind: rule_target,
                            region_id: None,
                            area_m2: None,
                        },
                    }
                })
                .collect();
            let areas: Vec<f64> = targets.iter().filter_map(|t| t.area_m2).collect();
            Ok(InterpretedFeature {
                id: f.id.clone(),
                feature_type: f.feature_type,
                values: f.values_with_units(spec.physics)?,
                resolved_area_m2: (!areas.is_empty()).then(|| areas.iter().sum()),
                targets,
            })
        })
        .collect()
}

fn extract_thermal_hotspots(grid: &BrickGrid, temp_k: &[f32], top_k: usize) -> Vec<Hotspot> {
    extract_scalar_hotspots(grid, temp_k, "temperature_k", top_k, |i| {
        grid.vol_frac[i] >= 0.5
    })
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
    use blocks_core::{Feature, Material, SolverSettings};
    use blocks_puzzle::validate_package;
    use std::collections::BTreeMap;

    #[test]
    fn session_end_to_end_rhai_structural_warm_start_compare_probe_and_study_bundle_export() {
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
        assert!(
            disp_delta.delta_pct < -30.0,
            "expected stiffer beam, got {disp_delta:?}"
        );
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

        // Export the study bundle (inspection folder)
        let tmp = std::env::temp_dir().join("blocks_engine_export_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let exp = session
            .export_study_bundle(&s1.study_id, &tmp, Some("cantilever_v1"), true, false)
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
            .export_study_bundle(&s.study_id, &tmp, Some("heated_block_cht"), true, false)
            .unwrap();
        assert!(exp.vti_file.unwrap().exists());
        let dm = validate_package(&tmp).unwrap();
        assert!(dm.fields.iter().any(|f| f.name == "temperature_k"));
        assert!(dm.fields.iter().any(|f| f.name == "velocity_m_s"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn a_faulted_gpu_falls_back_to_the_cpu_under_auto_and_fails_an_explicit_gpu_request() {
        let mut s = Session::new(512 * 1024 * 1024);
        if s.gpu.is_none() {
            eprintln!("no GPU adapter on this machine; fallback test skipped");
            return;
        }
        let m = s
            .load_geometry(LoadGeometryRequest {
                name: "bar".into(),
                source: GeometrySourceSpec::Box {
                    min_m: [0.0; 3],
                    max_m: [0.04, 0.008, 0.008],
                },
                target_voxels: None,
            })
            .unwrap()
            .model_id;
        let spec = |backend| StudySpec {
            name: "bar".into(),
            physics: Physics::HeatTransfer,
            solid_material: Some(Material::aluminum_6061_t6()),
            fluid_material: None,
            features: vec![
                Feature {
                    id: "hot".into(),
                    feature_type: FeatureType::Temperature,
                    targets: vec!["x_min".into()],
                    values: [("T".to_string(), 400.0)].into_iter().collect(),
                },
                Feature {
                    id: "cool".into(),
                    feature_type: FeatureType::Convection,
                    targets: vec!["x_max".into()],
                    values: [("h".to_string(), 500.0), ("T_inf".to_string(), 300.0)]
                        .into_iter()
                        .collect(),
                },
            ],
            settings: SolverSettings {
                voxel_size_m: Some(0.002),
                backend,
                ..Default::default()
            },
        };
        let auto = s
            .configure_study(&m, spec(BackendPreference::Auto), None)
            .unwrap()
            .study_id;
        let healthy = s.solve(&auto, SolveOptions::default(), None).unwrap();
        assert_ne!(healthy.backend_used, CPU_BACKEND);
        assert!(
            !healthy
                .confidence
                .physics_flags
                .iter()
                .any(|f| f.code == FLAG_GPU_FALLBACK_CPU)
        );

        // The device is lost: `auto` runs on the CPU and says so; an explicit GPU request fails.
        s.gpu
            .as_ref()
            .unwrap()
            .record_fault("GPU device lost (test)");
        let fell_back = s.solve(&auto, SolveOptions::default(), None).unwrap();
        assert_eq!(fell_back.backend_used, CPU_BACKEND);
        let flag = fell_back
            .confidence
            .physics_flags
            .iter()
            .find(|f| f.code == FLAG_GPU_FALLBACK_CPU)
            .expect("fallback flag");
        assert!(flag.message.contains("device lost"), "{}", flag.message);
        let t = |r: &SolveSummary| r.estimates.max_temperature_k.unwrap();
        assert!((t(&fell_back) - t(&healthy)).abs() < 0.05);

        let explicit = s
            .configure_study(&m, spec(BackendPreference::Gpu), None)
            .unwrap()
            .study_id;
        let e = s
            .solve(&explicit, SolveOptions::default(), None)
            .unwrap_err();
        assert_eq!(e.code(), "gpu_unavailable", "{e}");
    }
}
