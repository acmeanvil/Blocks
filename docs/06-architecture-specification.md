# 06 — Blocks Architecture Specification

**Status:** Draft v1.0  
**License:** MIT  
**Target Role:** Near-instant (**50 ms – 2 s**), **±20% accuracy** inline engineering analysis engine (Structural, Thermal, LBM Fluids & CHT) co-developed with **Sprint** (user-driven, AI-aided explicit B-Rep CAD) and **Clay** (AI-driven implicit/explicit hybrid CAD)—with seamless, zero-reentry escalation into **Puzzle** ([Puzzle](https://github.com/acmeanvil/Puzzle)) for high-fidelity verification and sign-off with AI agent assistance.

---

## Table of Contents

1. [Vision, Scope & Locked Decisions](#1-vision-scope--locked-decisions)
2. [System Topology & Crate Architecture](#2-system-topology--crate-architecture)
3. [Unified Geometry Ingestion (`blocks-geometry`)](#3-unified-geometry-ingestion-blocks-geometry)
4. [Shared `8³` Brick-Sparse Spatial Backbone (`blocks-grid`)](#4-shared-8³-brick-sparse-spatial-backbone-blocks-grid)
5. [GPU Compute & Mixed-Precision Architecture (`blocks-gpu`)](#5-gpu-compute--mixed-precision-architecture-blocks-gpu)
6. [Parallel Track A: Matrix-Free Structural & Thermal GMG](#6-parallel-track-a-matrix-free-structural--thermal-gmg)
7. [Parallel Track B: Streaming LBM Fluids & Shared-Grid CHT](#7-parallel-track-b-streaming-lbm-fluids--shared-grid-cht)
8. [The "Honest ±20%" Confidence & Escalation Engine](#8-the-honest-20-confidence--escalation-engine)
9. [Daemon, IPC, Shared Memory & MCP Interface (`blocksd` / `blocks-mcp`)](#9-daemon-ipc-shared-memory--mcp-interface-blocksd--blocks-mcp)
10. [Seamless `Blocks → Puzzle` Handoff Contract (`blocks-puzzle`)](#10-seamless-blocks--puzzle-handoff-contract-blocks-puzzle)
11. [Parallel Verification-First Roadmap & Acceptance Gates](#11-parallel-verification-first-roadmap--acceptance-gates)

---

## 1. Vision, Scope & Locked Decisions

### 1.1 The Two-Tier Simulation Paradigm

Industrial CAE fails designers during early iteration because body-fitted meshing and high-order sparse solves take minutes to hours. Conversely, naive voxel tools fail engineers if they hide large discretization errors or force the user to recreate the entire analysis model when moving to a verified FEM/CFD solver.

`Blocks` establishes a clean **two-tier engineering workflow** serving **two co-developed CAD modelers** and one sign-off verification suite:
- **Sprint** — User-driven, AI-aided **explicit B-Rep CAD** (OCCT + Manifold + WebGPU viewport + persistent `EntityRef` face IDs like `b1:F08`, `occ_housing/b1:F11` + Streamable HTTP MCP). Streams watertight, per-triangle `face_pick_id`-tagged meshes and `EntityRef`-anchored BCs to `Blocks`, and renders `Blocks` stress/sensitivity/thermal/flow fields directly in its WebGPU viewport.
- **Clay** — AI-driven **implicit/explicit hybrid CAD** (Rust + Fidget JIT SDFs + Rhai + MCP). Feeds analytical Fidget SDF tapes and named features directly into `Blocks`.
- **Puzzle** — Multi-solver Python **sign-off FEM/CFD suite** (12 solvers + ADR 0101 Design Packages + AI agent). Takes over once the `Sprint ↔ Blocks` or `Clay ↔ Blocks` design loop is in the ballpark.

| Tier | Engine | Latency Target | Accuracy Target | Primary Job |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Inline)** | **`Blocks`** (MIT, Rust + `wgpu`) | **50–300 ms** (warm structural/thermal)<br>**0.5–5 s** (streaming LBM fluid) | **±20%** (with explicit uncertainty bounds) | Real-time design validation while modeling & fast AI agent design loops |
| **Tier 2 (Sign-Off)** | **`Puzzle`** (GPL-3, Python + 12 solvers) | Seconds to hours | Mesh-converged engineering verification | Contacts, bolts/threads, welds, buckling, plasticity, fatigue, RANS/DES CFD, reports |

### 1.2 Locked Architectural Decisions

1. **Library Core First + Thin `blocksd` Daemon on Top:**
   - All solver logic, GPU resources, and warm-start state live in a pure Rust library (`blocks-engine`).
   - A thin out-of-process daemon (`blocksd`) wraps `blocks-engine` over local IPC (Unix socket / named pipe + `mmap` shared memory + optional local HTTP binary endpoint for Sprint's WebGPU/Python bridge) and MCP (`blocks-mcp`), serving as the **default integration boundary** for Sprint, Clay, Puzzle, external CAD tools, and remote GPU offload—providing process/GPU crash isolation and persistent VRAM warm-starting for every client.
   - Because the core is a clean Rust crate, Clay (or any Rust host) can optionally link `blocks-engine` in-process later for zero-copy `wgpu` viewport texture sharing if locked 60 FPS slider dragging demands it.
2. **Parallel Physics Development:**
   - **Track A (Matrix-Free Structural & Thermal GMG)** and **Track B (Streaming LBM Fluids)** are developed in parallel on top of one shared `8³` brick-sparse `wgpu` backbone, converging on shared-grid Conjugate Heat Transfer (CHT).
3. **Dual Geometry Input from Day 1:**
   - Both **implicit Fidget SDFs / Clay Rhai** and **face-tagged explicit meshes (Sprint indexed `face_pick_id` meshes, STL, 3MF, STEP)** are first-class inputs through a unified `GeometrySource` trait.
4. **Cross-Platform GPU Native (`wgpu` + CPU Fallback):**
   - Single WGSL compute kernel codebase targeting **Metal (Apple Silicon macOS)**, **Vulkan (Linux/Windows)**, and **DX12 (Windows)**, with a deterministic **Rayon + SIMD CPU fallback** for headless CI and GPU-less machines.
5. **Puzzle-Native Semantics:**
   - `Blocks` adopts Puzzle's exact feature vocabulary, SI unit conventions, and **ADR 0101 Design Package** contract so zero boundary conditions or materials are ever entered twice.

### 1.3 Explicit Non-Goals (Owned Exclusively by Puzzle)

To keep `Blocks` blisteringly fast and architecturally crisp, it deliberately **excludes**:
- Body-fitted tetrahedral/hexahedral meshing (Gmsh/Netgen)
- Frictional / nonlinear contact, bolt preload & threads, weld fatigue, fracture mechanics
- Large-strain plasticity, hyperelasticity, creep, nonlinear buckling
- Supersonic/transonic compressible CFD ($Ma > 0.3$) and wall-resolved high-$Re$ RANS/DES
- High-order $p$-FEM ($p \ge 3$) or arbitrary-depth hanging-node octree FEM

When a design hits any of these regimes, `Blocks`'s confidence engine explicitly flags it and triggers handoff to Puzzle.

---

## 2. System Topology & Crate Architecture

```mermaid
flowchart TB
    subgraph CLIENTS["Clients & Hosts"]
        SPRINT["Sprint Explicit CAD (Python / OCCT / WebGPU)\n(via blocksd IPC/HTTP binary + EntityRef tags)"]
        CLAY["Clay Implicit/Explicit CAD (Rust / Fidget)\n(via blocksd IPC or optional in-process)"]
        PUZZLE["Puzzle FEM/CFD (Python)\n(via blocksd / blocks-py / ADR 0101)"]
        AGENT["AI Agents (Claude Code / looking_glass / Sprint / Puzzle)\n(via blocks-mcp + sprint-mcp + clay-mcp + puzzle-mcp)"]
        EXT["External CAD / Scripts\n(CLI, STL/3MF/STEP)"]
    end

    subgraph SERVING["Serving & Binding Layer"]
        DAEMON["blocksd\n(Unix Socket / Named Pipe + mmap Shm\nWarm-start VRAM cache + crash isolation)"]
        MCP["blocks-mcp\n(MCP stdio/HTTP server)"]
        CLI["blocks-cli\n(Headless runs & benchmarks)"]
        PY["blocks-py (PyO3)\n(Optional Python wheel)"]
    end

    subgraph ENGINE["blocks-engine (Pure Rust Session Orchestrator)"]
        CORE["blocks-core\n(Puzzle-aligned Analysis IR, Units, Materials, ConfidenceReport)"]
        GEO["blocks-geometry\n(GeometrySource: Fidget SDF + STL/3MF/STEP BVH-SDF)"]
        GRID["blocks-grid\n(8³ Brick-Sparse Pool, Adjacency, SDF Areas/Normals, GMG Hierarchy)"]
        GPU["blocks-gpu\n(wgpu WGSL Compute Runtime + Rayon CPU Fallback)"]

        subgraph TRACKS["Parallel Physics Tracks"]
            SOLID["blocks-solid\n(Condensed-Q1 C3D8I GMG,\nSPR Stress, LOBPCG Modes)"]
            THERM["blocks-thermal\n(Scalar GMG, Exact SDF Area BCs,\nSteady & Transient)"]
            FLUID["blocks-fluid\n(D3Q19 TRT/Cumulant + LES,\nAA-Pattern, Bouzidi SDF, CHT)"]
        end

        HANDOFF["blocks-puzzle\n(ADR 0101 Package + blocks_estimate.json + Hotspots)"]
    end

    SPRINT --> DAEMON
    CLAY --> DAEMON
    CLAY -. "optional zero-copy" .-> ENGINE
    PUZZLE --> DAEMON
    PUZZLE --> PY
    AGENT --> MCP
    EXT --> CLI

    DAEMON --> ENGINE
    MCP --> DAEMON
    CLI --> ENGINE
    PY --> ENGINE

    CORE --> GRID
    GEO --> GRID
    GRID --> GPU
    GPU --> SOLID
    GPU --> THERM
    GPU --> FLUID
    SOLID --> HANDOFF
    THERM --> HANDOFF
    FLUID --> HANDOFF
```

### Cargo Workspace Layout

| Crate | Responsibility | Key Dependencies |
| :--- | :--- | :--- |
| `blocks-core` | Solver-neutral Analysis IR (matching Puzzle's catalog), SI units, material definitions, `ConfidenceReport`, error codes | `serde`, `serde_json`, `thiserror` |
| `blocks-geometry` | `GeometrySource` trait, Fidget JIT/VM evaluator, STL/3MF/STEP ingestion, BVH + narrow-band signed distance & feature tagging | `fidget` (MIT/MPL-2.0), `glam`, `rayon`, mesh/STEP loaders |
| `blocks-grid` | `8³` brick-sparse allocator, spatial hash, 6/27-neighbor brick adjacency table, SDF volume/area/normal extraction, GMG coarse levels, dirty-brick diffing | `blocks-core`, `blocks-geometry` |
| `blocks-gpu` | `ComputeBackend` trait, `wgpu` device/pipeline manager, WGSL shader library, `f32`/`f16` buffer pools, Rayon/SIMD CPU fallback | `wgpu`, `bytemuck`, `rayon`, `faer` |
| `blocks-solid` | Condensed-Q1 (`C3D8I`) operator, hybrid mixed-precision PCG-GMG, warm-starting, SDF-surface SPR stress recovery, LOBPCG modes, V2 SBM/AgFEM | `blocks-grid`, `blocks-gpu` |
| `blocks-thermal` | Scalar matrix-free GMG, closed-form cut-cell surface area convection/flux BCs, steady & Backward Euler transient, CHT interface | `blocks-grid`, `blocks-gpu` |
| `blocks-fluid` | D3Q19 TRT/Cumulant + Smagorinsky LES, AA-pattern in-place streaming (`fp16` storage), Bouzidi SDF curved walls, grid sequencing, CHT scalar transport | `blocks-grid`, `blocks-gpu` |
| `blocks-puzzle` | ADR 0101 Design Package writer/reader, `blocks_estimate.json` + hotspot/sizing field generator | `blocks-core`, `serde_json` |
| `blocks-engine` | High-level `Session` API managing model state, incremental rebuilds, warm-start caches, cancellation tokens, and CHT orchestration | All solver & handoff crates |
| `blocksd` | Persistent daemon: Unix socket / named pipe JSON-RPC + `mmap` shared memory for field arrays, GPU TDR recovery, idle timeout | `blocks-engine`, `tokio` / `interprocess` |
| `blocks-mcp` | MCP server exposing compact, agent-friendly tools (connects to `blocksd` or embeds `blocks-engine`) | `blocks-engine`, MCP SDK |
| `blocks-cli` | Standalone CLI, verification benchmark runner, VTI/VTU debug exporter | `blocks-engine`, `clap` |
| `blocks-py` | Optional `PyO3`/`maturin` wheel so Puzzle can call `Blocks` natively in Python | `blocks-engine`, `pyo3` |

---

## 3. Unified Geometry Ingestion (`blocks-geometry`)

Both implicit CAD (Clay/Fidget) and traditional faceted/B-rep CAD (STL/3MF/STEP) must produce the **exact same signed distance, normal, and boundary-tag queries** for the brick builder.

### 3.1 The `GeometrySource` Trait

```rust
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

pub enum IntervalClass {
    CompletelyInside,   // phi(x) < -margin everywhere in AABB
    CompletelyOutside,  // phi(x) > +margin everywhere in AABB
    Intersecting,       // may cross phi = 0; evaluate voxels inside
}

pub trait GeometrySource: Send + Sync {
    /// World-space bounding box of the solid/domain (in metres, SI).
    fn bounds(&self) -> Aabb;

    /// Content hash for incremental dirty-brick caching and run keys.
    fn content_hash(&self) -> u64;

    /// Fast coarse culling of an entire 8³ brick (plus halo margin).
    fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass;

    /// Batch-evaluate signed distance phi(x) (negative = solid, positive = fluid/void).
    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]);

    /// Optional exact analytical/central-difference unit normal on cut cells.
    fn eval_normal_batch(&self, points: &[[f32; 3]], out_n: &mut [[f32; 3]]);

    /// Named BC regions (e.g. "bolt_hole_1", "mount_face", "inlet").
    fn feature_regions(&self) -> &[FeatureRegion];

    /// Assigns each cut/boundary voxel to its owning named region ID (or 0 = untagged wall).
    fn tag_boundary_voxels(&self, points: &[[f32; 3]], normals: &[[f32; 3]], out_tags: &mut [u16]);
}
```

### 3.2 Backend A: Fidget SDF / Clay Rhai (Exact Implicit Path)

- **Inputs:**
  - *In-process:* Direct `fidget::Context` / `Node` handle from Clay.
  - *Over IPC (`blocksd`):* Serialized Fidget VM tape or Clay Rhai script (typically 1–50 KB—negligible IPC cost).
- **Interval Pruning:** Uses Fidget's native **interval arithmetic evaluator** (`IntervalEval`) in `classify_aabb`! An entire $8^3$ brick whose interval is strictly negative or strictly positive skips all 512 point evaluations—cutting geometry ingestion time by **5–15×** on sparse parts and lattices.
- **Feature Tagging:** Clay names features explicitly (`feature("bolt_hole_1", ...)`). Each named feature carries its own lightweight SDF tape (or bounding primitive); a boundary voxel receives the tag of the feature whose $|\phi_{\text{feat}}(\mathbf{x})|$ is minimal within tolerance $\le 0.75 h$.
- **True Distance Correction:** Because CSG Booleans on Fidget fields can violate $|\nabla \phi| = 1$ (Lipschitz distortion), `blocks-grid` normalizes local gradients ($\hat{\phi} \approx \phi / |\nabla \phi|$) or performs 2–3 fast GPU Eikonal re-distancing sweeps in the narrow band around $\phi = 0$ so cut-cell volume fractions, normals, and LBM $q$-distances are geometrically accurate.

### 3.3 Backend B: Explicit & Faceted Mesh-to-SDF (Sprint `face_pick_id`, STL / 3MF / STEP Path)

- **Inputs:**
  - **Sprint Direct Indexed Mesh (Zero-File Fast Path):** Accepts watertight indexed triangle buffers `(vertices: [f32; 3], indices: [u32; 3], face_pick_ids: [u16])` plus a `face_pick_id -> EntityRef` lookup table (`"b1:F08"`, `"occ_housing/b1:F11"`) directly in memory or over `blocksd` binary IPC / `mmap`. Every boundary voxel automatically inherits its exact `EntityRef` tag, and solved hotspots map cleanly back to the nearest Sprint `EntityRef` face ID!
  - **STL / 3MF:** Parsed directly in Rust (preserving 3MF object/component groups and face tags).
  - **STEP:** Supported via two paths to avoid bloating the pure-MIT core with heavy C++ OCCT build dependencies:
    1. *Preferred (Zero-Bloat):* Consumes a **Sprint Interchange Bundle** or **Puzzle ADR 0101 Design Package** (which already pairs STEP + `names.json` / `EntityRef` tags + tessellated surface/3MF) or invokes a lightweight optional tessellation helper (`occt`/`gmsh` subprocess, cached by file hash).
    2. *Optional feature flag (`step-native`):* Direct OpenCASCADE / pure-Rust NURBS tessellation adapter when running completely standalone.
- **Fast Mesh-to-SDF Pipeline:**
  1. Build a compact **LBVH / SAH BVH** over surface triangles (with per-triangle `region_id: u16` mapped from Sprint `face_pick_id`, 3MF groups, or `names.json` face signatures).
  2. Coarse $8^3$ brick culling via BVH AABB queries + **generalized winding number** (robust even on slightly non-watertight CAD meshes!).
  3. Compute exact signed distance $\phi$, closest-point normal $\mathbf{n}$, and closest-triangle `region_id` for all voxels in the narrow band ($|\phi| \le 2h$) in parallel across CPU threads or a WGSL BVH compute shader.
  4. Propagate interior/exterior sign cleanly to interior bricks without querying the BVH inside solid cores.

---

## 4. Shared `8³` Brick-Sparse Spatial Backbone (`blocks-grid`)

Both Matrix-Free GMG (Structural/Thermal) and LBM (Fluid) are **memory-bandwidth bound**. Pointer-chasing $2^3$ octrees kill GPU warp efficiency. Instead, `Blocks` uses a **flat two-level `8³` brick-sparse grid** (inspired by `NanoVDB` leaves and `AMReX` boxes) shared zero-copy across all physics.

### 4.1 Brick & Topology Memory Layout

```text
Domain Bounding Box (e.g. 256 × 256 × 256 effective voxels = 32 × 32 × 32 brick slots)
│
├── Coarse Brick Directory: u32[bx_max * by_max * bz_max]  (32³ × 4B = 128 KB!)
│     └── maps brick coordinate (bx, by, bz) ──▶ dense brick_id (or EMPTY = 0xFFFF_FFFF)
│
├── Brick Adjacency Table: u32[num_active_bricks][27]      (precomputed once on rebuild!)
│     └── direct dense index of all 26 neighbor bricks + self ──▶ ZERO hash lookups in GPU loops!
│
└── Contiguous SoA Brick Data Pools (indexed by brick_id * 512 + local_idx):
      ├── phi:          f32[N_bricks * 512]   // Narrow-band SDF at voxel centers/nodes
      ├── vol_frac:     f32[N_bricks * 512]   // Exact solid volume fraction v_e in [0, 1]
      ├── surf_area:    f32[N_bricks * 512]   // Exact SDF surface area A_e inside cut voxel
      ├── surf_normal:  u32[N_bricks * 512]   // Packed octahedral/snorm8x4 unit normal
      ├── flags_region: u32[N_bricks * 512]   // [16b region_id | 8b cell_class | 8b bc_mask]
      └── material_id:  u16[N_bricks * 512]   // Material table index (multi-material / graded)
```

> **Why a Precomputed 27-Neighbor Brick Table Matters:**  
> Inside a GPU workgroup processing one `8³` brick (512 voxels), the shader loads a **`10³` padded tile** (the `8³` brick + 1-voxel halo from its 26 neighbor bricks via `brick_adj[brick_id][0..27]`) directly into **GPU workgroup shared memory** (`var<workgroup>`). Every stencil evaluation (27-node elasticity, 7-point thermal, 19-velocity LBM) then executes **100% out of on-chip shared memory** with zero global hash lookups and coalesced global loads!

### 4.2 Cell Classification & Exact Sub-Voxel Geometry

Every voxel in an active brick is classified into one of four states:
- **`INTERIOR_SOLID`** ($\phi < -\frac{\sqrt{3}}{2} h$, $v_e = 1.0$): Pure branchless stencil.
- **`CUT_BOUNDARY`** ($|\phi| \le \frac{\sqrt{3}}{2} h$, $0 < v_e < 1$): Stores exact volume fraction $v_e$, linearized isosurface area $A_e$, normal $\mathbf{n}_e$, and BC tag.
- **`INTERIOR_FLUID`** ($\phi > +\frac{\sqrt{3}}{2} h$, $v_e = 0.0$): Active in LBM/CHT fluid domain; skipped in solid GMG.
- **`INACTIVE_VOID`**: Outside the active analysis domain (not allocated as a brick at all).

**Exact 20-FLOP Sub-Voxel Volume & Surface Area (Per Cut Cell):**  
From the 8 corner SDF values $\phi_{0..7}$ of a voxel cube (evaluated on the shared node grid):
1. Compute the linearized plane normal $\mathbf{n} = \nabla \phi / |\nabla \phi|$ and signed center offset $d = \phi_c / |\nabla \phi|$.
2. Use the closed-form **cube–half-space intersection formula** (or 8-point sub-sample / analytical plane-cube clip) to get exact $v_e \in [0, 1]$ and exact planar cut area $A_e \in [0, \sqrt{3} h^2]$ in ~20–35 FLOPs with zero branching.

### 4.3 Multigrid Hierarchy Inside the Brick Layout

Coarsening is purely geometric and requires zero complex tree rebalancing:

| Level | Brick Resolution | Voxel Spacing | Storage & Execution |
| :--- | :--- | :--- | :--- |
| **Level 0 (Fine)** | `8³` per active brick | $h$ | GPU `wgpu` sparse brick pool |
| **Level 1** | `4³` per active brick | $2h$ | GPU `wgpu` sparse brick pool (1:1 brick mapping!) |
| **Level 2** | `2³` per active brick | $4h$ | GPU `wgpu` sparse brick pool (1:1 brick mapping!) |
| **Level 3** | `1³` per active brick | $8h$ | Compact GPU/CPU coarse grid |
| **Level 4..C (Coarsest)** | Dense grid (<2,000 DOFs) | $16h, 32h\dots$ | **CPU `f64` direct Cholesky (`faer`)**, `<1 ms` |

Notice the elegance of levels $0 \to 1 \to 2 \to 3$: **every active `8³` fine brick maps directly to one `4³`, `2³`, and `1³` coarse brick at the exact same `brick_id`!** Restriction and prolongation between levels 0–3 require zero dynamic topology rebuilding!

### 4.4 Incremental Dirty-Brick Diffing (For Live Edits)

When geometry updates from version $k-1 \to k$:
1. Compare Fidget sub-expression hashes / dirty AABBs (or changed mesh bounding boxes) against the coarse brick directory.
2. Only bricks overlapping the modified region re-evaluate `GeometrySource`, update SDF/volume/area metadata, and rebuild coarse levels above them.
3. Unchanged bricks **retain their previous GPU solution buffers** ($\mathbf{u}^{(k-1)}$, $T^{(k-1)}$, $f_i^{(k-1)}$) in place for immediate warm-starting!

---

## 5. GPU Compute & Mixed-Precision Architecture (`blocks-gpu`)

### 5.1 Backend Portability (`wgpu` + CPU Fallback)

`blocks-gpu` exposes a thin `ComputeBackend` trait implemented by:
1. **`WgpuBackend` (Default):** Uses `wgpu` + WGSL compute shaders.
   - macOS (Apple Silicon): **Metal** (unified memory makes small CPU readbacks nearly free!)
   - Linux: **Vulkan**
   - Windows: **DX12 / Vulkan**
   - Feature detection: enables `SHADER_F16` when supported (Metal, modern Vulkan/DX12) for 2× tighter LBM population storage; gracefully falls back to packed `f32` (`pack2x16float` in WGSL core!) when `SHADER_F16` is absent.
2. **`CpuBackend` (Deterministic Fallback):** Parallel **Rayon** brick loops with portable SIMD, using the exact same algorithms and brick layout—guarantees 100% testability on GPU-less CI runners and machines without discrete/supported GPUs.

### 5.2 Solving WGSL's Lack of Hardware `f64` (Mixed-Precision Hybrid PCG-GMG)

Metal and standard WGSL do not support hardware `f64`. While `fp32` is already plenty accurate for thermal GMG and shifted-population LBM, pure `fp32` PCG can lose Krylov orthogonality on slender bending structures (where stiffness condition number scales as $\kappa \propto (L/t)^4$).

`Blocks` eliminates this failure mode cleanly via a **Mixed-Precision Hybrid PCG-GMG** loop:

```mermaid
flowchart LR
    R["Residual r (GPU fp32)"] --> VC["GMG V-Cycle Preconditioner\nz = M⁻¹ r\n(100% GPU fp32, >90% of compute)"]
    VC --> CS["Coarsest Level (<2k DOFs)\nCPU f64 Cholesky (faer)\n(<0.5 ms)"]
    CS --> VC
    VC --> DOT["Workgroup Partial Sums (GPU fp32)\n~512 floats (~2 KB readback)"]
    DOT --> CPU["Outer PCG Scalars α, β & Convergence\nCPU f64 Exact Reduction"]
    CPU --> UPD["Vector Update u, p, r (GPU fp32)"]
    UPD -->|"2–4 iters (warm)\n6–10 iters (cold)"| R
```

- **Zero Metal/WGSL blockers:** Requires only standard WGSL `f32`.
- **Full `f64` Krylov stability:** Dot-product catastrophic cancellation is impossible because partial sums are accumulated in `f64` on CPU (and on Apple Silicon unified memory, reading back 2 KB takes microseconds).
- **Termination Criterion:** Default inline relative residual `rel_res <= 1e-3` (configurable to `1e-5` for tighter checks). At `1e-3`, algebraic error is `<0.3%`—two orders of magnitude smaller than the ±20% modeling target.

### 5.3 Target VRAM & Latency Budgets

| Active Voxels | Effective Grid (Sparse ~15%) | Structural GMG VRAM | Structural Solve (Cold / Warm) | Thermal Solve (Cold / Warm) | LBM D3Q19 VRAM (`f16` store) | LBM Throughput (Mid GPU / M-Pro) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **100k** | ~$96^3$ | ~12 MB | 25 ms / **10 ms** | 8 ms / **4 ms** | ~6 MB | ~0.5–1.5 GLUPS (**<0.5 s**) |
| **500k** | ~$160^3$ | ~55 MB | 90 ms / **35 ms** | 25 ms / **10 ms** | ~28 MB | ~1–3 GLUPS (**0.8–2 s**) |
| **2M** | ~$256^3$ | ~210 MB | 320 ms / **110 ms** | 85 ms / **30 ms** | ~105 MB | ~2–5 GLUPS (**2–6 s**) |

---

## 6. Parallel Track A: Matrix-Free Structural & Thermal GMG

### 6.1 Structural Mechanics (`blocks-solid`)

#### Defeating Shear Locking Without Extra DOFs: Statically Condensed `C3D8I`
Standard 8-node trilinear hexahedra (`Q1`) suffer severe shear locking in bending—a rib or bracket wall 2–3 voxels thick is **30–60% too stiff**, immediately breaking the ±20% requirement.

Because every voxel is an **undistorted axis-aligned cube** of edge length $h$, statically condensing the 9 Wilson–Taylor incompatible bubble modes ($1-\xi^2, 1-\eta^2, 1-\zeta^2$) out of the element stiffness matrix produces a **single constant $24 \times 24$ condensed element stiffness matrix**:
$$\tilde{\mathbf{K}}_e(E, \nu, h) = E_e h \cdot \widehat{\mathbf{K}}_{\text{C3D8I}}(\nu)$$

- **Zero extra DOFs, identical 8-node stencil, zero extra VRAM bandwidth** compared to naive Q1!
- Reduces bending deflection error on a 2-voxel-thick cantilever from ~45% down to **~3–5%**.
- Matches Puzzle's own hexahedral element recommendation in Puzzle ADR 0109 (`docs/adr/0109-voxel-meshes-and-immersed-methods.md`).
- For multi-material or graded-lattice parts (e.g., Puzzle ADR 0104 density fields), $\widehat{\mathbf{K}}_{\text{C3D8I}}$ is decomposed into **two precomputed constant templates** ($\lambda$-template and $\mu$-template, or cached per material ID), keeping per-voxel memory reads to just `(E_e, nu_e)` or `material_id`.

#### Cut-Cell Conditioning & Staircase Stress Elimination (V1 → V2)
Naive binary voxelization causes **50–150% fake von Mises stress spikes** at artificial 90° surface steps, while naive Finite Cell Method ($\alpha = 10^{-8}$) destroys Jacobi/Chebyshev GMG convergence. `Blocks` addresses both cleanly:

- **V1 (Baseline — Fast & Unconditionally Well-Conditioned):**
  1. **Stabilized Volume-Fraction Stiffness:** Each active cut cell multiplies $\tilde{\mathbf{K}}_e$ by effective density $\tilde{v}_e = \max(v_e, v_{\min})$ (with $v_{\min} = 0.05$ for cut cells having $v_e \ge 0.05$; cells with $v_e < 0.05$ are excluded from the active solid mask unless needed for connectivity). This bounds local stiffness contrast to $\le 20\times$, preserving crisp Chebyshev-Jacobi GMG convergence.
  2. **Consistent Boundary Load Integration:**
     - *Force / Traction / Pressure:* Distributed onto cut-cell nodes weighted by the **exact SDF cut area $A_e$** and surface normal $\mathbf{n}_e$ (so total applied force $\sum \mathbf{f}_i = \mathbf{F}_{\text{exact}}$ to machine precision—never distorted by staircased area!).
     - *Dirichlet (`fixed`, `displacement`, `symmetry`):* Applied via strong nodal elimination on boundary nodes tagged with the matching `region_id` (or Nitsche penalty on cut faces in V2).
     - *Body loads (`gravity`, `acceleration`, `rotation`, `body_temperature`):* Weighted by exact cell volume fraction $v_e h^3$.
  3. **SDF-Surface SPR Stress Recovery (The Key Stress Fix):**
     - Raw stresses at stair-stepped exterior corners are **never reported** as peak design stresses.
     - Instead, stresses $\boldsymbol{\sigma}$ are evaluated at interior / well-supported cell centers ($v_e \ge 0.5$) and projected onto the smooth **$\phi(\mathbf{x}) = 0$ SDF isosurface** via local **Superconvergent Patch Recovery (SPR) / Weighted Moving Least Squares** over a $3 \times 3 \times 3$ neighborhood of well-supported cells.
     - This filters out non-physical 90° voxel-corner singularities while preserving genuine geometric stress risers (fillets, holes, notches) to within ±15–20%.

- **V2 (Accuracy Upgrade — Activated Where Benchmarks Demand ±5–10%):**
  - **Shifted Boundary Method (SBM)** on curved Dirichlet/Neumann boundaries: keeps the matrix-free interior stencil 100% uncut and shifts boundary conditions from $\phi=0$ to surrogate voxel faces via the exact SDF distance vector $\mathbf{d} = -\phi \nabla \phi$.
  - **Cell Aggregation (AgFEM):** Algebraically constrains tiny cut cells ($v_e < 0.25$) to their best interior neighbor, keeping SPD symmetry without arbitrary $v_{\min}$ clamping.

#### GMG Smoother, Coarsening & Fast Modal Preview
- **Smoother:** 3rd-order **Chebyshev polynomial of weighted Jacobi** (strictly symmetric, zero race conditions on GPU, uses exact precomputed block-diagonal $3 \times 3$ inverse per node for strong cross-component elasticity smoothing!).
- **Coarse Operator:** Rediscretized on coarse brick levels using volume-averaged stiffness $\bar{E}_c = \frac{1}{8}\sum v_e E_e$ (with optional Galerkin $R K P$ on levels 3–C where DOF counts are tiny, ensuring robustness for thin/slender structures).
- **Modal Preview:** Reuses the exact same `K*u` WGSL kernel + lumped diagonal mass matrix `M` inside 6–10 iterations of GMG-preconditioned **LOBPCG** to report the first 3–6 natural frequencies and mode shapes in ~150–300 ms.

### 6.2 Thermal Conduction (`blocks-thermal`)

- **Operator:** 1-DOF/node scalar Q1 Laplacian (matrix-free on the exact same `8³` brick pool; ~3–5× faster than structural).
- **Exact 20-FLOP Surface Area Fix:** Staircased voxel faces overestimate surface area by ~1.5× in 3D, breaking convective cooling predictions. `blocks-thermal` uses the precomputed exact SDF cut area $A_e$ per boundary voxel directly in the matrix-free operator:
  - **Convection (`convection`):** Adds $h A_e T$ to the operator diagonal / node stencil and $h A_e T_\infty$ to the RHS.
  - **Heat Flux (`heat_flux`):** Adds $q'' A_e$ to the RHS.
  - **Volumetric Heat (`heat_generation`):** Adds $\dot{q}''' v_e h^3$ to the RHS.
  - **Prescribed Temperature (`temperature`):** Strong nodal elimination (V1) or SBM/Nitsche (V2).
- **Steady & Transient:** Transient stepping uses implicit **Backward Euler** $\left(\frac{\rho c_p v_e h^3}{\Delta t} \mathbf{M}_{\text{lump}} + \mathbf{K}\right)\mathbf{T}^{n+1} = \mathbf{f}^{n+1} + \frac{\mathbf{M}_{\text{lump}}}{\Delta t}\mathbf{T}^n$, which is unconditionally stable and converges in 2–4 GMG iterations per step.
- **Thermo-Structural One-Way Coupling:** Solved $T(\mathbf{x})$ maps zero-copy on GPU directly into `blocks-solid` as `body_temperature` thermal strain $\boldsymbol{\varepsilon}_{\text{th}} = \alpha (T - T_{\text{ref}}) \mathbf{I}$.

---

## 7. Parallel Track B: Streaming LBM Fluids & Shared-Grid CHT

### 7.1 Core LBM Architecture (`blocks-fluid`)

Inline CFD must be **unconditionally stable on coarse grids**, **memory-compact**, and **visually immediate**:

| Component | Design Choice | Engineering Rationale |
| :--- | :--- | :--- |
| **Velocity Set** | **D3Q19** | 30% less VRAM/bandwidth than D3Q27; well within ±20% accuracy for internal/external incompressible engineering flows |
| **Collision Operator** | **Cumulant (or Cascaded/TRT) + Smagorinsky LES** | Never blows up at high $Re$ on coarse inline grids; Smagorinsky eddy viscosity $\nu_t = (C_s \Delta)^2 |\mathbf{S}|$ automatically stabilizes under-resolved shear layers |
| **Streaming & Memory** | **In-place AA-Pattern (or Esoteric Pull)**, SoA inside `8³` bricks | Halves VRAM (single population buffer instead of A-B ping-pong); coalesced GPU warp accesses |
| **Precision** | Shifted populations $\delta f_i = f_i - w_i$ stored in **`fp16`**, collided in **`fp32`** | **~38–42 bytes/fluid voxel** (1M fluid voxels = ~40 MB VRAM) while preserving ~6 digits of macroscopic velocity/pressure accuracy |
| **Curved Walls** | **Bouzidi Interpolated Bounce-Back** using exact SDF link fractions $q_i \in (0, 1]$ | Eliminates staircased drag and narrow-channel $\Delta P$ errors without refining the grid |
| **Open BCs** | Regularized / Zou–He `velocity_inlet` & `mass_flow_inlet`, non-reflecting `pressure_outlet`, free-slip `symmetry` | Exact match to Puzzle's `fluid_flow` feature catalog |

### 7.2 Making 3D CFD Feel Instant During Modeling

1. **Coarse-to-Fine Grid Sequencing (`2h → h`):**
   - On a cold start, initialize and advance the flow on **Level 1 ($2h$ bricks)** first: $8\times$ fewer fluid cells and $2\times$ larger $\Delta t$ give **$16\times$ faster** initial pressure/wake establishment.
   - Prolongate macroscopic $(\rho, \mathbf{u})$ to **Level 0 ($h$)**, reconstruct equilibrium + non-equilibrium populations, and polish to steady/quasi-steady convergence.
2. **Incremental Geometry Warm-Starting:**
   - When the user edits a duct, baffle, or airfoil, unchanged fluid bricks keep $f_i^{(k-1)}$ in VRAM; newly-exposed fluid voxels initialize to $f_i^{\text{eq}}(\bar{\rho}, \bar{\mathbf{u}})$ from fluid neighbors. Flow re-equilibrates **5–10× faster** than cold start.
3. **Progressive Streaming Preview:**
   - Rather than blocking for 3 seconds, `blocks-fluid` emits live downsampled velocity/pressure slices and running engineering metrics ($\Delta P$, drag $C_d$, lift $C_l$, mass-balance residual) every ~50–100 ms until the convergence criterion (e.g., $|\Delta P(t) - \Delta P(t-T)| / |\Delta P| < 1\%$) is met—or the user edits geometry again and preempts the run!

### 7.3 Shared-Grid Inline Conjugate Heat Transfer (CHT)

Because solid ($\phi \le 0$) and fluid ($\phi > 0$) occupy the **exact same `8³` brick pool in GPU VRAM**:
1. Advance LBM momentum (`blocks-fluid`) to quasi-steady velocity $\mathbf{u}_f$ (or sub-cycle momentum for buoyant/transient cases).
2. Solve fluid energy transport via either a **D3Q7 thermal LBM** or **hybrid FV upwind advection-diffusion** on fluid voxels using $\mathbf{u}_f$, coupled directly at $\phi = 0$ cut voxels to **`blocks-thermal`'s implicit GMG** in the solid (enforcing $T_s = T_f$ and $k_s \nabla T_s \cdot \mathbf{n} = k_f \nabla T_f \cdot \mathbf{n}$ via harmonic conductivity weighting and exact SDF cut area $A_e$).
3. Using implicit GMG in the solid completely avoids explicit CFL stiffness when solid thermal diffusivity $\alpha_s \gg \alpha_f$ (e.g., copper/aluminum heatsink in air)—zero host-device copies and zero surface remeshing!

---

## 8. The "Honest ±20%" Confidence & Escalation Engine

A fast ±20% solver must never masquerade as a converged sign-off solve. Every `Blocks` run computes and attaches a structured **`ConfidenceReport`** alongside its scalar summaries and field outputs:

```json
{
  "overall_grade": "ballpark_reliable",
  "estimated_uncertainty": {
    "displacement_pct": 7.4,
    "peak_stress_pct": 16.2,
    "method": "two_level_gmg_richardson"
  },
  "geometry_resolution": {
    "voxel_size_m": 0.00125,
    "active_voxels": 342100,
    "min_wall_voxels": 3.2,
    "underresolved_regions": []
  },
  "physics_flags": [
    {
      "code": "near_yield",
      "severity": "warning",
      "message": "Peak recovered von Mises (218 MPa) is 87% of yield (250 MPa); verify local stress concentration in Puzzle."
    }
  ],
  "omitted_physics": [],
  "ready_for_puzzle": {
    "recommended": true,
    "reason": "Design meets stiffness target with 1.15x margin; close to yield—escalate to Puzzle for converged fillet stress."
  }
}
```

### How Each Confidence Check Is Computed Cheaply

| Check | Zero/Low-Cost Mechanism | Action / Flag |
| :--- | :--- | :--- |
| **Grid Uncertainty (`±%`)** | Compare Level 0 solution $\mathbf{u}_h$ against prolongated Level 1 solution $P\mathbf{u}_{2h}$ already inside the GMG hierarchy (or last coarse-grid sequencing state in LBM) | Quantifies discretization uncertainty; flags `grid_unconverged` if `> 20%` |
| **Thin-Wall / Narrow-Channel Check** | Local SDF thickness estimate on boundary voxels ($2 |\phi_{\text{medial}}|$ / ray-pair distance across active bricks) | Flags `thin_wall_underresolved` if structural wall `< 2` voxels or fluid channel `< 3` voxels |
| **Linearity & Yield Check** | Compare $\max \sigma_{\text{vM}} / \sigma_y$, max strain $\max \|\boldsymbol{\varepsilon}\|$, and $\max \|\mathbf{u}\| / L_{\text{char}}$ | Flags `yield_exceeded` (needs Puzzle plasticity) or `large_deflection` ($>5\%$, needs Puzzle `NLGEOM`) |
| **Fluid Regime Check** | Track $\max Ma = \|\mathbf{u}\| / c_s$, mass conservation error, and estimated wall $y^+$ | Flags `high_mach` ($Ma > 0.25$), `lbm_not_steady`, or `coarse_boundary_layer` |
| **Omitted Physics Check** | Inspect input study spec for multi-body contacts, bolts, welds, buckling, fatigue, or nonlinear materials | Flags `simplified_as_bonded` / `requires_puzzle_solver` |

---

## 9. Daemon, IPC, Shared Memory & MCP Interface (`blocksd` / `blocks-mcp`)

### 9.1 `blocks-engine::Session` (Library Core First)

```rust
pub struct Session {
    gpu: Arc<dyn ComputeBackend>,       // Persistent wgpu::Device + compiled WGSL pipelines
    models: HashMap<ModelId, ModelState>, // Cached brick grids, adjacency, warm-start buffers
    memory_budget_bytes: usize,         // Hard VRAM cap to prevent GPU OOM / TDR
}
```

Every operation takes a `CancellationToken` so a new CAD slider drag immediately preempts an in-flight solve between GMG iterations or LBM streaming batches (sub-10 ms cancellation latency).

### 9.2 `blocksd` (Out-of-Process Daemon)

- **Control Plane:** JSON-RPC 2.0 (or MessagePack-RPC) over:
  - Unix domain socket (`$XDG_RUNTIME_DIR/blocks.sock` / `/tmp/blocks-$UID.sock`) on macOS/Linux
  - Named pipe (`\\.\pipe\blocks-$USER`) on Windows
  - Local HTTP/binary endpoint (for **Sprint's** Python/WebGPU `sprint_verify(mode="blocks")` client)
  - Optional SSH-tunneled / TLS TCP listener for **remote GPU workstation offload**
- **Data Plane (`mmap` Shared Memory Ring Buffer):**
  - Small requests (Fidget tape, parameters, scalar summaries, `ConfidenceReport`, hotspot boxes) travel directly over the control socket.
  - Large volumetric/isosurface fields (displacements, von Mises stresses, LBM live velocity slices) are written into a **pre-allocated `mmap` shared-memory segment**; the control message sends only `(shm_id, offset, len, layout)`—cutting local IPC transfer to **~2–10 ms** for 500k voxels!
- **Lifecycle & Resilience:**
  - Auto-spawned on demand by clients if no socket is listening; shuts down cleanly after configurable idle timeout (e.g., 15 min) to release VRAM.
  - If a GPU device-lost / TDR / OOM occurs, `blocksd` exits non-zero and the client automatically respawns it on the next request without losing a single byte of CAD or Puzzle project state.

### 9.3 `blocks-mcp` (AI Agent Tool Surface)

Follows Puzzle's MCP discipline (Puzzle ADR 0015 & ADR 0110): **compact engineering summaries, never raw arrays, structured error codes, and explicit confidence flags**.

| MCP Tool | Purpose |
| :--- | :--- |
| `blocks_load_geometry` | Ingest a Fidget/Clay script, STL/3MF/STEP, or ADR 0101 package; returns `model_id`, bounds, named regions, and auto-recommended voxel spacing |
| `blocks_configure_study` | Set physics (`solid_mechanics`, `heat_transfer`, `fluid_flow`, `cht`), material, and BCs using Puzzle's exact feature names & SI units |
| `blocks_solve` | Run (or warm-start re-solve) at target resolution/budget; returns peak metrics, reactions/$\Delta P$, solve time, and `ConfidenceReport` |
| `blocks_probe` | Query exact values, gradients, or safety factors at coordinates, named regions, or top-$k$ hotspots |
| `blocks_compare` | Diff two design iterations (e.g., mass delta, stiffness delta, peak stress/temp/$\Delta P$ delta) |
| `blocks_export_puzzle` | Emit a complete **ADR 0101 Design Package** + `blocks_estimate.json` ready for Puzzle's `design_import` |

---

## 10. Seamless `Blocks → Puzzle` Handoff Contract (`blocks-puzzle`)

### 10.1 Shared Feature Vocabulary (Zero Translation Drift)

`Blocks` directly implements the subset of Puzzle's `CATALOG` (`src/puzzle/model/catalog.py`) that makes sense for inline voxel analysis, using identical feature names, parameter keys, and SI units (plus lossless aliases for Sprint's `EntityRef` tag schema, e.g. `fixed_support → fixed`, `bearing_load → force`/`traction`, and mm/MPa unit normalization):

| Puzzle Physics | Supported `Blocks` Features (Exact Names & Keys) |
| :--- | :--- |
| `solid_mechanics` | `fixed`, `displacement` (`x,y,z`), `symmetry`, `antisymmetry`, `force` (`x,y,z`), `pressure` (`p`), `traction` (`tx,ty,tz`), `gravity` (`gx,gy,gz`), `acceleration` (`ax,ay,az`), `rotation` (`omega,x0,y0,z0,nx,ny,nz`), `body_force` (`fx,fy,fz`), `body_temperature` (`T`) |
| `heat_transfer` | `temperature` (`T`), `symmetry`, `heat_flux` (`q`), `convection` (`h,T_inf`), `heat_generation` (`q`) |
| `fluid_flow` | `velocity_inlet` (`U`), `mass_flow_inlet` (`m_dot`), `pressure_outlet` (`p`), `wall`, `symmetry` |

### 10.2 The Escalation Bundle (ADR 0101 + `blocks_estimate.json`)

When the engineer or AI agent calls `blocks_export_puzzle`, `blocks-puzzle` emits a standard **Puzzle ADR 0101 Design Package** directory:

```text
<design_name>_handoff/
├── design.json            # Standard Puzzle ADR 0101 manifest (format: 1, units, parts, parameters, fields)
├── names.json             # Face/region names + geometric signatures (kind, area, centre, normal, bbox)
├── <part>.step / .3mf     # Exact B-rep / closed mesh from Clay or source CAD
├── blocks_fields.vti      # Optional voxel SDF + Blocks stress/temp/velocity/gradient field
└── blocks_estimate.json   # Blocks study spec + ballpark results + hotspot mesh-refinement hints
```

#### `blocks_estimate.json` Schema (Key Contents)
1. **`study_spec`:** Complete physics, material references (matching Puzzle's `generic.toml` / user library), and every BC feature attached to its `names.json` selection name.
2. **`estimates`:** Ballpark scalar outputs (max displacement, peak von Mises, reaction forces, max/min temperature, total heat flow, $\Delta P$, drag, first $N$ natural frequencies) + `ConfidenceReport`.
3. **`mesh_hints` (Hotspot Oracle for Puzzle's Gmsh Mesher!):**
   - Top-$k$ high-gradient / high-stress / high-vorticity regions expressed as **`ball` and `box` refinement controls** (`center`, `radius`/`extents`, `suggested_size_m`, `reason`) directly translatable into Puzzle's `MeshRecipe.controls` (Puzzle ADR 0019)!
   - Optional normalized sizing scalar field in `blocks_fields.vti` usable as a Gmsh background field (Puzzle ADR 0066).

### 10.3 End-to-End AI Agent Workflow Across Clay + Blocks + Puzzle

```mermaid
sequenceDiagram
    participant U as Engineer / AI Agent
    participant C as Clay MCP
    participant B as Blocks MCP (blocksd)
    participant P as Puzzle MCP

    loop Fast Design Iteration (seconds per loop)
        U->>C: Edit Rhai script (thicken rib, move holes, adjust channels)
        C-->>U: Updated Fidget tape + named features
        U->>B: blocks_solve (warm-started from previous bricks)
        B-->>U: 1.42 mm (±8%), 185 MPa (±15%), ΔP=420 Pa + ConfidenceReport
    end

    Note over U,B: Design is "in the ballpark" (target margin met or physics limit hit)

    U->>B: blocks_export_puzzle(out_dir)
    B-->>U: ADR 0101 Design Package + blocks_estimate.json (BCs + hotspots)
    U->>P: design_import(out_dir) + apply study_spec & mesh_hints
    P->>P: Auto-refine Gmsh at Blocks hotspots, add contacts/bolts/fatigue, run CalculiX/OpenFOAM
    P-->>U: Verified 1.36 mm (-4% vs Blocks), 198 MPa (+7% vs Blocks), FoS=1.26
    opt Field-Driven Refinement (ADR 0108)
        U->>P: design_fields_export(stress/temp)
        U->>C: Drive lattice density / wall thickness from verified Puzzle fields
    end
```

### 10.4 Secondary Reuse Inside Puzzle

Because `Blocks` is MIT-licensed and exposes `blocksd` + `blocks-py`, Puzzle can optionally leverage `Blocks` in two additional ways without coupling release cycles:
1. **ADR 0109 Immersed/Voxel Prototype:** Satisfies the benchmark criteria in Puzzle ADR 0109 (`0109-voxel-meshes-and-immersed-methods.md`) directly against Puzzle's verification suite.
2. **ADR 0063 DOE / Optimisation Pre-Screener:** Rapidly screens 50–200 candidate parameter points in seconds, sending only the Pareto-promising top 5–10 designs to CalculiX / Code_Aster / OpenFOAM.

---

## 11. Parallel Verification-First Roadmap & Acceptance Gates

Every milestone must pass **quantitative accuracy benchmarks** (against closed-form analytical solutions and Puzzle's verified CalculiX/OpenFOAM solvers) **and wall-clock latency targets** before moving on.

```mermaid
flowchart LR
    subgraph M0["M0: Shared Foundation"]
        M0A["blocks-core IR\n+ GeometrySource\n(Fidget + STL/3MF/STEP)"]
        M0B["8³ Brick-Sparse Grid\n+ Adjacency + Exact SDF Vol/Area\n+ wgpu / CPU Backend"]
        M0A --> M0B
    end

    subgraph TA["Track A: GMG (Structural & Thermal)"]
        A1["M1-A: Thermal GMG\n+ Exact SDF Area BCs"]
        A2["M2-A: Condensed-Q1 C3D8I\n+ Hybrid PCG + SPR Stress"]
        A3["Warm-Start, 2-Level Uncertainty\n+ LOBPCG Modal Preview"]
        A1 --> A2 --> A3
    end

    subgraph TB["Track B: LBM (Fluids)"]
        B1["M1-B: D3Q19 AA-Pattern\n+ TRT/Cumulant + LES + Bouzidi"]
        B2["M2-B: Open BCs, Grid Sequencing\n+ Progressive Live Streaming"]
        B1 --> B2
    end

    subgraph CONV["Convergence & Integration"]
        C1["M3: blocksd (IPC + mmap Shm)\n+ blocks-mcp + Puzzle ADR 0101 Handoff"]
        C2["M4: Shared-Grid Inline CHT\n(Track A + Track B)"]
        C3["M5: V2 Accuracy Upgrades\n(SBM / AgFEM + 2-Level Patch Refine)"]
    end

    M0B --> A1
    M0B --> B1
    A3 --> C1
    B2 --> C1
    A3 --> C2
    B2 --> C2
    C1 --> C3
    C2 --> C3
```

### Quantitative Verification Benchmarks & Acceptance Gates

| Milestone | Benchmark Case | Reference Ground Truth | Accuracy Gate | Latency Gate (250k–500k voxels, GPU) |
| :--- | :--- | :--- | :--- | :--- |
| **M0 — Core & Grid** | Fidget gyroid + STL bracket brick build & exact surface area | Analytical / watertight mesh volume & area | Volume & area **< 1%** error | **< 40 ms** cold, **< 10 ms** incremental |
| **M1-A — Thermal GMG** | 3D convective pin-fin + hollow cylinder conduction | Analytical Bessel / 1D-3D fin & Puzzle CalculiX | Max $T$ & heat flux **< 5%** error | **< 30 ms** cold, **< 12 ms** warm |
| **M2-A — Structural GMG** | Cantilever beam (**2 & 4 voxels thick!**) | Timoshenko closed-form | Tip deflection **< 8%** (proves zero shear locking!) | **< 80 ms** cold, **< 30 ms** warm |
| **M2-A — Structural Stress** | Plate with circular hole + Clay L-bracket | Kirsch ($K_t = 3.0$) & Puzzle CalculiX | Deflection **< 10%**, SPR peak stress **< 20%** | **< 120 ms** cold, **< 45 ms** warm |
| **M2-A — Modal Preview** | Cantilever first 3 bending/torsion modes | Puzzle CalculiX `examples/cantilever` (~209 Hz) | $f_1, f_2, f_3$ **< 10%** | **< 250 ms** |
| **M1-B — LBM Internal** | 3D Poiseuille pipe & bent duct (curved SDF wall) | Hagen–Poiseuille & Puzzle OpenFOAM | Pressure drop $\Delta P$ **< 10%** | **< 1.5 s** steady (live preview < 150 ms) |
| **M2-B — LBM External** | Flow past cylinder / bluff body ($Re = 100$–$10^4$) | Published $C_d$ & Puzzle OpenFOAM | Drag $C_d$ **< 20%** | **< 3 s** (warm edit **< 0.8 s**) |
| **M3 — Agent Handoff** | End-to-end Clay → `blocksd`/`blocks-mcp` → Puzzle CalculiX | Automated CI agent test | Zero lost BCs; Puzzle auto-refines at hotspots; calibration delta **< 20%** | Full inline iteration **< 200 ms** |
| **M4 — Inline CHT** | Heated pin-fin heatsink in channel flow | Puzzle OpenFOAM / Elmer CHT | Peak solid $T$ & $\Delta P$ **< 15%** | **< 4 s** coupled steady |
