# 06 — Blocks Architecture Specification

**Describes:** the code in this repository as of **2026-12-30** (daemon API version 3).
**License:** MIT.

This document describes what Blocks does today. Everything an earlier draft promised that the
code does not do is listed, once, in [§13 Not implemented / roadmap](#13-not-implemented--roadmap-as-of-2026-12-30).
If a capability is not described in §1–§12 it does not exist, whatever older documents, commit
messages or code comments say.

How to run and operate the daemon is in [operations.md](operations.md).

---

## Contents

1. [What Blocks is](#1-what-blocks-is)
2. [Process model](#2-process-model)
3. [Crates](#3-crates)
4. [Geometry input](#4-geometry-input)
5. [Grid and memory](#5-grid-and-memory)
6. [Solvers and measured accuracy](#6-solvers-and-measured-accuracy)
7. [Confidence report](#7-confidence-report)
8. [Capabilities](#8-capabilities)
9. [Daemon: authentication, routes, jobs, limits, errors](#9-daemon-authentication-routes-jobs-limits-errors)
10. [Sprint verify contract](#10-sprint-verify-contract)
11. [MCP server](#11-mcp-server)
12. [Study bundles and the route to Puzzle](#12-study-bundles-and-the-route-to-puzzle)
13. [Not implemented / roadmap](#13-not-implemented--roadmap-as-of-2026-12-30)

---

## 1. What Blocks is

Blocks is a Rust workspace that answers "is this design in the ballpark?" on a voxel grid built
directly from an implicit SDF or a triangle mesh, without a body-fitted mesh. It solves four kinds
of study: linear-static structural, heat conduction, incompressible laminar/LES fluid flow by the
lattice-Boltzmann method, and conjugate heat transfer.

It has three users:

- **Sprint** (explicit B-Rep CAD, Python) calls the `blocksd` daemon over authenticated loopback
  HTTP and shows the result in its viewport.
- **Clay** (implicit CAD, Rust) links `blocks-engine` in-process as a library.
- **AI agents** use the `blocks-mcp` stdio server.

The design goal is an answer in 50 ms – 2 s within ±20 %. **That goal is not enforced.** No
automated suite measures latency, and accuracy is asserted only on the canonical cases in §6.
Every solve returns a `ConfidenceReport` (§7); read it rather than assuming the goal was met.

Blocks does not do, and does not approximate: contact, bolt preload, plasticity, large strain,
buckling, fatigue, compressible flow, wall-resolved turbulence. When a study needs those, the
report recommends escalating to a high-fidelity solver (§7, §12).

## 2. Process model

```
Sprint ──HTTP (loopback, bearer token)──┐
blocks-mcp --socket ──Unix socket───────┤
blocks (CLI) serve ═ blocksd            ├─► blocksd ─► one solver worker thread ─► Session
                                        │              (bounded queue, per-job cancel token)
Clay ──────────── links blocks-engine in-process (no daemon) ─────────────────────► Session
blocks-mcp (no --socket), blocks solve ── own in-process Session
```

- **`blocks_engine::Session`** owns loaded models, configured studies, cached grids and solved
  fields. It is single-threaded from the caller's point of view; solvers parallelise internally
  with Rayon and, where noted in §6, `wgpu`.
- **`blocksd`** is one process per user per socket path (a pidfile lock, `<socket>.pid`, enforces
  this). One **solver worker thread** owns the `Session`. Every operation that touches the session
  is a **job** with an id, a state (`queued`, `running`, `succeeded`, `failed`, `cancelled`) and
  its own cancellation token. There is no global cancel flag and no session mutex.
- The job queue is bounded (default 32 waiting behind the running job). A submit to a full queue
  fails immediately with `busy`.
- Each job runs under `catch_unwind`. A panic fails that job only (`internal_panic`); the session
  is rebuilt and `session_generation` (reported by `/v1/health`) is incremented. All model and
  study ids from the previous generation are gone, and clients must reload.
- `health`, `capabilities`, `metrics`, job status and cancel never touch the session, so they
  answer while a solve is running.
- HTTP and the Unix socket each serve a connection per thread, capped (default 64 per transport).
  The HTTP server is hand-written on `std::net`; there is no async runtime.
- The daemon exits on `SIGTERM`/`SIGINT`, when idle for `--idle-timeout-s` (default 900 s), or if
  the solver worker stops. On exit it cancels all jobs, waits up to 5 s, and removes its socket,
  token file and pidfile.
- **Unix only** (macOS, Linux). On any other target `blocksd` fails to compile with an explicit
  message (§13).

**Session memory.** A session has a byte budget (`--memory-mb`, default 1024 MiB; minimum 64 MiB).
Solved fields of the least-recently-used studies are evicted to stay inside it; an evicted study
answers `not_solved` and must be solved again. `drop_study` / `drop_model` free memory explicitly.
Otherwise models and studies live until the daemon exits.

## 3. Crates

| Crate | What it contains |
| :--- | :--- |
| `blocks-core` | Study IR (`StudySpec`, `Feature`, `Physics`), materials, `ConfidenceReport`, `BlocksError`, the capabilities table |
| `blocks-geometry` | `GeometrySource` trait; Fidget/Rhai SDF source; mesh source (indexed mesh, STL, 3MF) with BVH distance and winding-number sign; box/sphere/cylinder primitives |
| `blocks-grid` | `8³` brick-sparse voxel grid, cut-cell volume fraction / area / normal, region tags, 1:1 brick multigrid hierarchy |
| `blocks-gpu` | `wgpu` compute backend, CPU (Rayon) backend, dense `f64` Cholesky for coarse grids |
| `blocks-solid` | Structural solver, AgFEM variant, modal preview, patch refinement, stress recovery, two-level error estimate |
| `blocks-thermal` | Thermal conduction solver, SBM variant, two-level error estimate |
| `blocks-fluid` | D3Q19 lattice-Boltzmann solver, grid sequencing, drag by momentum exchange |
| `blocks-cht` | Conjugate heat transfer: LBM flow + coupled solid/fluid energy solve |
| `blocks-engine` | `Session`: load geometry → configure study → solve → probe / compare / export |
| `blocks-puzzle` | Study-bundle writer, design-package reader (geometry input), Sprint manifest translator, JSON Schema helpers. The crate name is historical; it has no connection to a Puzzle import |
| `blocksd` | The daemon |
| `blocks-mcp` | MCP stdio server |
| `blocks-cli` | `blocks` binary: `info`, `solve`, `check-package`, `mcp`, `serve` |

Known layering defect: `blocks-engine` depends on `blocks-puzzle` for the export types it returns.

## 4. Geometry input

`GET /v1/capabilities` lists the accepted source kinds (`geometry_sources`) and whether each can
carry named regions, which boundary conditions need.

| Kind | Named regions | Notes |
| :--- | :--- | :--- |
| `rhai` | yes | Rhai script evaluated to a Fidget SDF; `unit_scale` converts model units to metres |
| `sprint_mesh` | yes | Indexed triangles with a per-triangle face pick id and a pick-id → `EntityRef` map (§10) |
| `design_package` | yes | A folder with `design.json` + `names.json` + a mesh, used as geometry input only (§12) |
| `stl_file`, `three_mf_file` | no | A raw mesh has no face names, so region-targeted boundary conditions cannot be applied to it |
| `box` | yes | Faces are named regions |
| `sphere`, `cylinder` | no | |

Clay passes a `fidget` expression tree in-process. Mesh sources compute signed distance with a
BVH closest-triangle query and take the inside/outside sign from the generalised winding number.

STEP files are not read (§13). File paths from daemon or MCP clients are accepted only inside a
configured workspace root (§9.1).

## 5. Grid and memory

The domain is covered by `8³`-voxel bricks; only bricks that intersect the solid (or, for fluid
and CHT studies, the fluid box) are allocated. Each voxel slot stores signed distance, solid volume
fraction, cut surface area, surface normal, flags/region id and a material index. Coarse multigrid
levels reuse the brick layout (`4³`, `2³`, `1³` per brick).

A geometry edit rebuilds the whole grid. The grid is cached per model and reused only when the
geometry hash, voxel size and domain mode are all unchanged. (A per-brick update routine exists in
`blocks-grid` but no solve path calls it; see §13.)

### Memory per voxel, as implemented

These are the figures the engine's pre-solve guard uses (`crates/blocks-engine/src/session.rs`),
counted from the arrays the solvers allocate. A **slot** is one voxel of an allocated brick
(`active_bricks × 512`), whether or not it holds material.

| What | Bytes | Per |
| :--- | ---: | :--- |
| Brick grid | 22 | slot |
| Thermal GMG-PCG working set | 72 | slot |
| Structural GMG-PCG working set | 500 | active solid voxel |
| Structural result field | 4 | slot |
| Modal preview | 36 × modes | active solid voxel |
| D3Q19 LBM (two `f32` population buffers, returned populations, wall-link fractions, macroscopic state, result) | 337 | slot |
| CHT energy stage, on top of the LBM | 160 | slot |

The `2h` companion solve used by the error estimate (structural, thermal) or by grid sequencing
(fluid, CHT with `fluid_sequenced`) adds one eighth to the working set.

So a fluid study costs about 359 B per slot and a CHT study about 519 B per slot; one million
slots is roughly 340 MiB and 495 MiB. LBM populations are stored as `f32` in two buffers; there is
no half-precision storage and no in-place streaming.

The guard runs twice: before the grid is built (bounding-box estimate) and after (exact counts).
A study that does not fit is refused with `memory_budget_exceeded` (HTTP 422) and a message that
gives the estimate; nothing is truncated to make it fit. The budget bounds the engine's own
arrays. It is **not** a GPU memory cap: `wgpu` buffer allocation is not budgeted (§13).

## 6. Solvers and measured accuracy

**How to read the accuracy figures.** Each figure is the error printed by the named in-repo test
against a closed-form or handbook reference, from a run of `cargo test -p <crate> --lib -- --nocapture`
on 2026-12-30 (Apple M5 Pro; GPU cases on Metal). Each is **one canonical geometry**. Most cases
call the solver crate directly rather than going through `Session`, so they validate the numerical
method, not every code path a client request takes. They are not a guarantee for other
geometries. Timings are deliberately not quoted: the run was an unoptimised test build and no
latency benchmark exists.

### 6.1 Structural (`blocks-solid`) — linear static

- Matrix-free 8-node hexahedral elements with statically condensed incompatible modes, one element
  per voxel; cut voxels are weighted by solid volume fraction.
- Conjugate gradients preconditioned by a geometric multigrid V-cycle with a 3×3 block-Jacobi
  smoother and a dense `f64` Cholesky solve on the coarsest level; outer reductions in `f64`.
- Runs on the CPU unless the study's backend preference is explicitly `gpu`, in which case the GPU
  applies the stiffness operator. `SolveSummary.backend_used` says which ran.
- Stress is evaluated at element Gauss points and averaged to nodes with a volume-fraction
  weight. Code comments call this "SPR"; it is weighted nodal averaging, not a superconvergent
  patch fit. Hotspots are the top-K von Mises locations mapped to the nearest named region.
- Options: `enable_agfem` / `enable_sbm` (cell-aggregated cut-cell elements with a shifted
  boundary, CPU only); `refine_hotspots` (local `h → h/2` patch solve around the top hotspots);
  `modal_modes` (lowest natural frequencies by GMG-preconditioned subspace iteration with lumped
  mass, at most 12).
- Loads and constraints: see the capabilities table (§8).

| Test (`blocks-solid`) | Quantity | Result | Reference | Error |
| :--- | :--- | ---: | ---: | ---: |
| `m2a_benchmark_timoshenko_cantilever…`, 2 voxels thick | tip deflection | 1.506 mm | 1.603 mm | 6.1 % |
| same, 4 voxels thick | tip deflection | 1.564 mm | 1.603 mm | 2.4 % |
| same, 4 voxels thick | peak von Mises | 122.8 MPa | 120.0 MPa | 2.3 % |
| same, modal | first frequency | 206.6 Hz | 203.8 Hz | 1.4 % |
| `m2a_benchmark_kirsch_plate_with_hole…` | stress concentration K_t | 2.62 | 3.14 | 16.5 % |
| `m5c_local_patch_refinement…` (coarse → patch) | K_t | 3.20 → 3.02 | 3.14 | 1.9 % → 3.7 % |
| `m5b_agfem_exact_volume_cantilever…`, default | tip deflection | 0.652 mm | 1.008 mm | 35.3 % |
| same, with AgFEM + SBM | tip deflection | 0.844 mm | 1.008 mm | 16.2 % |

The last two rows are a beam whose thickness is a non-integer 3.57 voxels: the default solver is
outside 20 % there, and AgFEM + SBM brings it inside. Thin, non-grid-aligned walls are the known
weak case. In the Kirsch patch-refinement case the refined patch is further from the reference than
the coarse result.

### 6.2 Thermal (`blocks-thermal`) — steady and transient conduction

- Matrix-free cell-centred finite-volume conduction operator with cut-cell face conductances and
  cut-cell surface areas for convection, heat-flux and temperature boundary conditions, plus
  volumetric heat generation.
- Conjugate gradients preconditioned by a 4-level geometric multigrid with a dense `f64` coarse
  Cholesky solve. Uses the GPU operator when a GPU is available; the SBM variant is CPU only.
- **Steady state only through `Session`.** The solver crate has an implicit transient step,
  exercised by one test (below), but the session never passes a previous temperature field, so no
  client can request a transient study (§13).
- Option `enable_sbm`: shifted-boundary treatment of curved temperature boundaries.

| Test (`blocks-thermal`) | Quantity | Result | Reference | Error |
| :--- | :--- | ---: | ---: | ---: |
| `m1a_benchmark_3d_convective_pin_fin…` | heat flow | 10.396 W | 10.493 W | 0.9 % |
| same | tip temperature | 348.86 K | 348.88 K | 0.02 % |
| same, GPU vs CPU | heat flow | identical to 4 decimals | | |
| `m1a_benchmark_curved_hollow_cylinder…` | heat flow | 706.5 W | 741.6 W | 4.7 % |
| `m5a_sbm_curved_hollow_cylinder…`, default | heat flow | 1693.0 W | 1483.1 W | 14.2 % |
| same, with SBM | heat flow | 1507.9 W | 1483.1 W | 1.7 % |
| `m1a_transient_lumped_cooling…` (solver crate only) | mean temperature at t = τ | 323.79 K | 322.58 K | 1.5 % (as printed by the test) |
| `dirichlet_face_position_sweep…` | worst profile error over 40 face positions | | | 0.16 % of ΔT |

### 6.3 Fluid (`blocks-fluid`) — lattice Boltzmann

- D3Q19 lattice, two-relaxation-time collision (Λ = 3/16) with a Smagorinsky sub-grid model,
  interpolated bounce-back on curved walls using the SDF wall distance, Guo body forcing, velocity
  inlet and pressure outlet on domain faces.
- CPU (Rayon) and `wgpu` implementations.
- The step budget is three flow-through times of the domain, capped at 20 000 steps unless
  `fluid_max_steps` is given; a truncated budget is reported as a warning.
- **Viscosity floor.** To stay stable on a coarse grid the engine keeps the cell Reynolds number
  at or below 20, raising the simulated viscosity above the material's when necessary. When this
  engages the summary reports the ratio of simulated to physical viscosity and the confidence
  report carries an `artificial_viscosity` warning above 1.5×. A result with a raised viscosity
  is not a solution for the fluid that was specified.
- Option `fluid_sequenced`: solve on `2h` first, then `h`.
- Drag and lift by momentum exchange.

| Test (`blocks-fluid`) | Quantity | Result | Reference | Error |
| :--- | :--- | ---: | ---: | ---: |
| `m1b_benchmark_3d_circular_hagen_poiseuille_pipe…` | peak velocity | 2.48 mm/s | 2.50 mm/s | 0.8 % |
| same | mean velocity | 1.24 mm/s | 1.25 mm/s | 1.0 % |
| same, GPU vs CPU after 40 steps | relative difference | 1.7 × 10⁻⁷ | | |
| `m2b_benchmark_sphere_drag_re100…` | drag coefficient | 0.961 | 1.092 (Schiller–Naumann) | 12.0 % |

### 6.4 Conjugate heat transfer (`blocks-cht`)

- The LBM flow of §6.3, then one coupled solid + fluid energy equation on the same grid: finite
  volume, harmonic-mean conductance across the solid–fluid interface, first-order upwind advection,
  solved by BiCGSTAB with a Galerkin multigrid preconditioner in `f64`.
- Steady state only. The flow is not affected by temperature: buoyancy and thermal radiation are
  not modelled, and the confidence report lists both as omitted physics.

| Test (`blocks-cht`) | Quantity | Result | Reference | Error |
| :--- | :--- | ---: | ---: | ---: |
| `m4_benchmark_heated_pin_fin_heatsink…` (k_s/k_f = 6500) | solid temperature rise | 34.79 K | 30.21 K (correlation) | 15.2 % |
| same | fluid bulk temperature rise | 7.01 K | 6.88 K | 1.9 % (computed here from the two printed values) |
| same | energy balance, out vs in | 2.030 W | 2.000 W | 1.5 % |

The solid-temperature reference is an empirical correlation, so 15 % is agreement between two
approximations rather than a measured error.

### 6.5 Cancellation

Every solver entry point the session calls takes the job's cancel token (structural, AgFEM,
modal, patch refinement, thermal, SBM, the `2h` estimate solves, LBM, CHT), and the session checks
it before the solve and after the grid build. A cancelled solve returns `cancelled` and nothing
from it is cached. How quickly a given solver notices is not measured.

## 7. Confidence report

Every `SolveSummary` carries a `ConfidenceReport`:

- `overall_grade`: `ballpark_reliable`, `directional_only` or `low_confidence_escalate`.
- Discretisation estimates, from a **real second solve on a `2h` grid** (structural, thermal):
  `100·|Q_h − Q_2h| / |Q_h|` for the engineering quantity. No convergence order is assumed, so it
  over-states the error of a second-order quantity by about 3×. If the `2h` solve cannot be done
  the estimate is absent and the report says so; no figure is substituted.
- Physics flags with a severity, for example `artificial_viscosity`, `lbm_step_budget_truncated`.
- `escalation`: `{ "recommended": bool, "reason": string }` — whether a high-fidelity solver
  should check this result. It is advice about the result. It says nothing about any other
  application being able to import anything.

On the in-repo cases the estimate bounds the true error (`two_level_estimate_tracks_…` tests):
structural cantilever, true 5.8 % / estimated 9.3 % at h = 2.5 mm and 2.3 % / 3.5 % at 1.25 mm;
thermal pin fin heat flow, true 0.6 % / estimated 2.1 % and 1.7 % / 2.3 %.

Non-finite results are errors (`solver_failure` with `data.reason = "non_finite_result"`).
Ill-posed studies are refused with `ill_posed`: a structural model with no constraint or with a
free rigid-body mode, a zero load vector, a boundary condition whose region resolves to no surface
voxels, a steady thermal model with no temperature or convection condition, a fluid study with no
inlet. Neither is returned as a graded result.

## 8. Capabilities

`GET /v1/capabilities` (RPC `capabilities`, MCP `blocks_capabilities`, `blocks info`) returns the
single machine-readable table of what the engine accepts. Clients should build their UI from it
instead of hard-coding lists.

```jsonc
{
  "schema_version": "…", "api_version": 3,
  "physics": [ { "physics": "solid_mechanics",
                 "features": [ { "type": "pressure",
                                 "values": [ { "key": "p", "unit": "Pa", "required": true } ],
                                 "target": "region", "notes": "" } ] } ],
  "solver_options": { "agfem": true, "sbm": true, "modal_modes_max": 12, "refine_hotspots": true },
  "geometry_sources": [ { "kind": "sprint_mesh", "named_regions": true } ],
  "sprint_manifest": { "schema_version": "0.2", "bc_kinds": [ … ], "units": { … }, … }
}
```

`/v1/health` returns `capabilities_hash` (16 hex digits, FNV-1a 64 of the document) so a client
can cache the table and refetch only when the hash changes.

The feature table on 2026-12-30 (all values SI):

| Physics | Feature `type` | Values | Target |
| :--- | :--- | :--- | :--- |
| `solid_mechanics` | `fixed` | — | region |
| | `displacement` | `x`, `y`, `z` [m] | region |
| | `force` | `x`, `y`, `z` [N] | region |
| | `pressure` | `p` [Pa] (required) | region |
| | `traction` | `tx`, `ty`, `tz` [Pa] | region |
| | `gravity` | `gx`, `gy`, `gz` [m/s²] | whole body |
| `heat_transfer` | `temperature` | `T` [K] (required) | region |
| | `heat_flux` | `q` [W/m²] (required) | region |
| | `convection` | `h` [W/(m²·K)], `T_inf` [K] (both required) | region |
| | `heat_generation` | `q` [W/m³] (required) | whole body |
| | `symmetry` | — | none |
| `fluid_flow` | `velocity_inlet` | `U` or `x`,`y`,`z` [m/s] | domain face |
| | `pressure_outlet` | `p` [Pa] (required) | domain face |
| | `wall` | — | none |
| | `body_force` | `fx`, `fy`, `fz` [N/m³] | whole fluid |
| `conjugate_heat_transfer` | the four fluid features, with optional inlet `T` [K] | | |
| | `temperature` | `T` [K] (required) | region |
| | `heat_flux` | `q` [W/m²] or `Q` [W] | region |
| | `heat_generation` | `q` [W/m³] (required) | whole body |

Domain faces are `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`. A feature that is not in
the table for the study's physics is refused with `unsupported_feature`; a missing required value
is refused with `invalid_parameter`. Nothing is defaulted.

The live endpoint is authoritative; this table is a dated copy.

## 9. Daemon: authentication, routes, jobs, limits, errors

### 9.1 Authentication and containment

- **HTTP** binds `127.0.0.1:27184` by default. Every route except `GET /v1/live` requires
  `Authorization: Bearer <token>` (constant-time comparison). The token is random per launch,
  written mode 0600 to `<runtime dir>/http-token`, and removed on exit.
- The `Host` header must be `127.0.0.1:<port>`, `localhost:<port>` or `[::1]:<port>`; any request
  with an `Origin` header is refused; a `POST` with a body must be `application/json`. Together
  these stop a web page from driving the daemon.
- A non-loopback bind requires `--allow-remote`. HTTP is plain text: there is no TLS, and on a
  non-loopback address the token is visible on the network path.
- **Unix socket** `<runtime dir>/blocks.sock`, mode 0600 inside a 0700 directory, and every
  connection's peer uid must equal the daemon's.
- **File paths** supplied by clients (mesh files, design-package folders, export folders) are
  refused unless they lie inside a `--workspace-root`. The default is no roots. `..` is never
  accepted, symlinks are resolved before the check, and the refusal message does not reveal
  whether the path exists.

### 9.2 HTTP routes (API version 3)

| Route | Purpose |
| :--- | :--- |
| `GET /v1/live` | Unauthenticated liveness: `{name, version}` |
| `GET /v1/health` | `status`, `name`, `version`, `api_version`, `backend`, `session_generation`, `capabilities_hash`, `sprint_manifest_schema_version`, `memory_budget_bytes`, `uptime_s`, `jobs`, `workspace_roots_configured`. 503 when the solver worker is down |
| `GET /v1/capabilities` | §8 |
| `GET /v1/metrics` | Counters (JSON) |
| `POST /v1/rpc` | JSON-RPC 2.0; the HTTP status mirrors the outcome |
| `POST /v1/sprint/verify` | Synchronous Sprint verify (§10) |
| `DELETE /v1/studies/{id}` | Free a study |
| `DELETE /v1/models/{id}` | Free a model and its studies |
| `GET /v1/fields/{study_id}` | Which result fields exist for a solved study, with unit, kind, components and grid (§9.8) |
| `GET /v1/fields/{study_id}/{field}` | Binary little-endian `f32` field; `X-Blocks-Field`, `-Unit`, `-Kind`, `-Components`, `-Dims`, `-Origin`, `-Voxel-Size`, `-Encoding` headers (§9.8) |
| `POST /v1/jobs` | Submit `{method, params}` → `202 {job_id}` |
| `GET /v1/jobs`, `GET /v1/jobs/{id}` | List jobs / job status |
| `GET /v1/jobs/{id}/result?wait_ms=N` | `202` while pending, `200` with the result, or the job's error. `wait_ms` is capped at 60 000 |
| `POST /v1/jobs/{id}/cancel`, `DELETE /v1/jobs/{id}` | Cancel that job |

`POST /solve` (the pre-v3 alias of the verify route) is gone and answers 404.

### 9.3 JSON-RPC methods

Available on the Unix socket (newline-delimited) and on `POST /v1/rpc`:
`health`, `capabilities`, `metrics`, `load_geometry`, `plan_voxel_size`, `update_geometry`,
`configure_study`, `solve`, `probe`, `list_fields`, `compare`, `drop_study`, `drop_model`, `export_study_bundle`,
`export_results`, `sprint_verify`, `job_submit`, `job_status`, `job_result`, `job_list`,
`job_cancel` (alias `cancel`).

`plan_voxel_size` chooses a voxel size for a surface mesh before a structural or thermal solve,
or assesses the one given in `voxel_size_m`. It stores nothing. It measures the thickness behind
every named region, aims for 8 voxels through the thinnest one (up to 16 while the solve stays
under 100 000 voxels) and 2 per inside radius passed in `concave_radii` (up to 400 000 voxels),
and stops at the memory budget and at `max_grid_voxels`. `limited_by` says which of these set the
size. `verdict` is `resolved` (8 or more voxels), `marginal` (4 to 8) or `unresolved` (under 4);
`thin_regions` names the regions that fall short, for which a full-fidelity solver is the right
tool. The reasons for these numbers are in `crates/blocks-engine/src/plan.rs`.

`export_puzzle` no longer exists (`method_not_found`). `publish_field_shm` answers `removed`:
the shared-memory field transport was deleted, and fields are served over HTTP.

### 9.4 Jobs

- Session-touching RPC calls made synchronously are jobs too; they simply wait for their own
  result. `POST /v1/jobs` returns immediately.
- A job is cancelled by id. A queued job is removed; a running job's token is set and the solver
  stops at its next poll.
- `POST /v1/sprint/verify` accepts `client_job_id` (1–64 characters of `[A-Za-z0-9_-]`). The call
  then runs as a job with exactly that id, so a client can cancel its own in-flight verify with
  `POST /v1/jobs/{client_job_id}/cancel` on a second connection. Reusing an id that is still in the
  job table is refused with `job_id_conflict`.
- The last 256 finished jobs are kept for status and result queries.
- **Progress.** Every job status carries `progress`: `null` until the job reports something,
  then `{phase, iteration, max_iterations, residual, fraction}`. `phase` is a string; the other
  four are numbers or `null`. A value is `null` whenever the solver did not report it: the daemon
  never estimates an iteration count, a residual or a fraction, a non-finite residual is sent as
  `null`, and `fraction` is clamped to `[0, 1]`. The last report stays on a finished job. Phases
  the daemon reports itself are `loading_geometry`, `configuring_study`, `extracting_field` and
  `exporting`.
  During a solve the object is the engine's own report, once per solver iteration
  (`Session::solve_with_progress`). `phase` is then one of `grid_build`, `structural_pcg`,
  `agfem_pcg`, `thermal_pcg`, `thermal_sbm_pcg`, `lbm_time_stepping`, `cht_energy_bicgstab`,
  `modal_subspace`, prefixed with `error_estimate/`, `patch_refinement/`, `modal/` or
  `modal_error_estimate/` when it is not the main solve; clients should treat the list as open.
  `iteration` restarts in every phase. `fraction` is non-null only for `lbm_time_stepping`
  (step over step budget); no fraction is derived from an iteration cap, because an iterative
  solve usually stops before its cap. Inside the two modal stages only the subspace iteration
  carries numbers: its inner linear solves restart for every mode and sweep, so they are
  reported by phase alone (`rpc::job_progress_from_engine`).
- `POST /v1/jobs` (RPC `job_submit`) accepts the same optional `client_job_id` next to `method`
  and `params`, with the same rules: the job is addressed by that id on every job route, a
  malformed id is `invalid_params`, an id still in the job table is `job_id_conflict`.

### 9.5 Limits (defaults)

| Limit | Default | Flag |
| :--- | :--- | :--- |
| Request body / IPC line | 256 MiB | `--max-body-mb` |
| Header line | 8 KiB | — |
| Header count | 64 | — |
| Time to receive one whole request | 30 s | `--request-timeout-s` |
| Concurrent connections per transport | 64 | `--max-connections` |
| Jobs waiting behind the running one | 32 | `--max-queued-jobs` |
| Engine memory budget | 1024 MiB | `--memory-mb` |
| Idle time before exit | 900 s | `--idle-timeout-s` |
| Result long-poll | 60 s | — |
| Finished jobs retained | 256 | — |
| Modal modes | 12 | — |
| Sprint face tags per mesh | 65 535 | — |

### 9.6 Errors

Every HTTP error body is `{"error_code": "...", "message": "...", ...}`
(`schemas/error-body.schema.json`); JSON-RPC errors carry the same `error_code` next to the
numeric `code`. Clients must branch on `error_code`, never on message text. Engine errors are
mapped by their Rust variant; no message matching is involved.

| `error_code` | RPC code | HTTP | Meaning |
| :--- | ---: | ---: | :--- |
| `parse_error` | −32700 | 400 | Body is not JSON |
| `invalid_request` | −32600 | 400 | Not a valid request object |
| `method_not_found` | −32601 | 404 | Unknown RPC method |
| `route_not_found` | — | 404 | Unknown HTTP route |
| `invalid_params` | −32602 | 400 | Wrong or unknown parameters; bad `client_job_id` |
| `invalid_parameter`, `invalid_geometry`, `invalid_mesh`, `unbounded_sdf`, `empty_domain`, `unsupported_feature`, `ill_posed`, `memory_budget_exceeded` | −32602 | 422 | The request is well-formed but the engine refuses the study; the code says why |
| `not_found` | −32002 | 404 | Unknown model, study, job or field |
| `not_solved` | −32010 | 409 | The study exists but has no result (never solved, or evicted) |
| `path_not_allowed` | −32003 | 403 | File path outside the workspace roots |
| `cancelled` | −32004 | 409 | The job was cancelled |
| `job_id_conflict` | −32013 | 409 | `client_job_id` already in use |
| `busy` | −32005 | 503 | Job queue full |
| `unavailable` | −32012 | 503 | Solver worker down or daemon stopping |
| `removed` | −32011 | 410 | Feature deleted (`publish_field_shm`) |
| `solver_failure` | −32000 | 500 | Solver did not converge or produced a non-finite result |
| `gpu_unavailable` | −32008 | 500 | A GPU was required and none is usable |
| `internal_panic` | −32006 | 500 | The job panicked; the session was rebuilt |
| `io_error` | −32007 | 500 | File-system failure |
| `internal_error` | −32603 | 500 | Anything else |

Requests refused before they reach a method use the same body shape with their own codes, among
them `unauthorized` (401), `forbidden_host` and `forbidden_origin` (403), `method_not_allowed`
(405), `payload_too_large` (413) and `malformed_request` (400). The full set is asserted in
`crates/blocksd/tests/http_security.rs`.

### 9.7 Published schemas

`schemas/` holds JSON Schema (draft 2020-12) generated from the Rust types:
`sprint-verify-request.schema.json`, `sprint-verify-response.schema.json`,
`error-body.schema.json`, `job-status.schema.json` (with `progress`),
`result-fields.schema.json` (the `result_fields` list of a physics),
`study-fields.schema.json` (`GET /v1/fields/{study_id}`) and `exported-results.schema.json`
(`export_results`, and the content of `results.json`). `cargo test -p blocksd --test schemas`
fails if they are stale; regenerate with
`BLOCKS_UPDATE_SCHEMAS=1 cargo test -p blocksd --test schemas`. CI regenerates them and fails on
a diff. Other clients should validate against these files in their own CI. The MCP server builds
its tool schemas with the same generator (§11).

### 9.8 Result fields

**Which fields exist.** Each entry of `physics[]` in `/v1/capabilities` lists
`result_fields: [{name, unit, kind, label, available}]`, where `kind` is `scalar` (one value per
voxel) or `vector` (three) and `available` says in plain text when the field exists. The table
comes from the engine (`blocks_core::capabilities()`); the daemon holds no list of its own. A
name may contain the template `<n>` for a numbered family. The fields one
solved study actually has are listed by `GET /v1/fields/{study_id}` (RPC `list_fields`):
`{study_id, physics, fields: [{name, unit, kind, label, components, min, max}], grid: {dims,
origin_m, voxel_size_m}, encoding}`, with `mode_shape_1..k` expanded. `min` and `max` are over
the voxels that have a value (for a vector, of its magnitude) and are `null` when none has.
A field that does not exist for the study is not listed and is
refused by name (422 `invalid_parameter`) on the field route; it is never served as zeros.

Fields, by physics tag:

| Physics | Field | Unit | Kind | Exists when |
| :--- | :--- | :--- | :--- | :--- |
| `solid_mechanics` | `von_mises_pa` | Pa | scalar | static result |
| `solid_mechanics` | `displacement` | m | vector | static result |
| `solid_mechanics` | `displacement_magnitude` | m | scalar | static result |
| `solid_mechanics` | `safety_factor` | 1 | scalar | the material has a yield strength |
| `solid_mechanics` | `mode_shape_<n>` | 1 | vector | one per computed mode (`modal_modes > 0`); largest displacement scaled to 1 |
| `heat_transfer` | `temperature_k` | K | scalar | always |
| `heat_transfer` | `heat_flux_magnitude` | W/m² | scalar | always |
| `fluid_flow` | `velocity` | m/s | vector | always |
| `fluid_flow` | `velocity_mag_m_s` | m/s | scalar | always |
| `fluid_flow` | `pressure_pa` | Pa | scalar | always |
| `conjugate_heat_transfer` | `temperature_k`, `velocity`, `velocity_mag_m_s`, `pressure_pa` | as above | | always |

Names the engine already used were kept rather than renamed, and no alias exists. Clients must
read the names from `result_fields`, not hard-code them. `sdf_m` (the geometry's signed distance,
not a result) and `default` (the study's primary field) are also served by the field route but
are not listed.

**Binary encoding** of `GET /v1/fields/{study_id}/{field}`: raw IEEE-754 `f32`, little-endian,
`dims[0] * dims[1] * dims[2] * components` values. Voxel `(x, y, z)` is at index
`i = x + dims[0] * (y + dims[1] * z)` (x varies fastest). A vector field is interleaved: the
x, y, z components of voxel `i` are values `3i`, `3i+1`, `3i+2`. The centre of voxel `(x, y, z)`
is `origin + (index + 0.5) * voxel_size` in metres. Voxels with no value hold 0.0 (293.15 for
conjugate-heat-transfer temperature outside the grid). The response headers repeat the
unit, kind, component count, dims, origin and voxel size, and `X-Blocks-Encoding` is
`f32-le; order=x-fastest; layout=interleaved`.

**Probe.** Each entry of `points[]` in a `probe` result carries, besides the engine's typed
members, `fields: [{name, unit, kind, value}]`: one row for every result field that has a value
at that point (`value` is a number, or `[x, y, z]` for a vector), under the same names as
`result_fields`. The rows are produced by the engine and agree with the typed members. A field
with no value at a point has no row; nothing is zero-filled.

**Export.** RPC `export_results {study_id, out_dir, format?, overwrite?}` writes every field of
the study to `out_dir/results.vti` (VTK XML ImageData, ascii, one `CellData` array per field with
`NumberOfComponents` 1 or 3 and a `unit` attribute holding the SI unit) and `out_dir/results.json`
(the returned document: study, physics, grid, and per field its name, unit, kind, label,
components, and the same `min` and `max` as the listing). `out_dir` must
be inside a workspace root; an existing `results.vti` or `results.json` is replaced only with
`overwrite: true`; both files are written under temporary names and renamed. `format` accepts
only `vti` (anything else is `unsupported_feature`). A field containing a non-finite value fails
the export instead of being written. The CLI equivalent is `blocks solve <file>
--export-results <dir>`. The export is tested by reading the file back and comparing it value
for value with the binary field route. The grid is regular, so ImageData represents it exactly;
an unstructured (VTU) export is not implemented.

## 10. Sprint verify contract

`POST /v1/sprint/verify` takes a tagged triangle mesh and a manifest, and runs one linear-static,
single-material structural study.

`refine_hotspots` (default 0) re-solves that many of the highest stress hotspots on a local patch
at half the voxel size. The reported peak and safety factor then come from the patches; the stress
field stays at the global voxel size.

- **Manifest `schema_version` must be `"0.2"`.** Unknown keys anywhere are refused.
- **`units` is mandatory** (`length`, `force`, `stress`). `units.length` must agree with the mesh's
  `vertices_in_mm` flag (`"mm"` ⇔ `true`, `"m"` ⇔ `false`); a disagreement is refused, not guessed.
- **Boundary conditions** carry `kind`, never `type`. Accepted kinds: `fixed_support` / `fixed`,
  `force_load` / `force` / `bearing_load` (`force_n`, N), `pressure` (`pressure_mpa`, MPa),
  `displacement` (`displacement_mm`, mm). `pressure_pa` is not accepted. `bearing_load` is applied
  as a uniformly distributed total force, and the response says so.
  `pinned_support` and `frictionless_support` are refused by name: Blocks cannot model them and
  does not substitute something else.
- **Materials:** exactly one, with `E_mpa`, `nu`, `rho_kg_m3`, `yield_mpa`.
- **Face ids:** `face_pick_ids` are `u32`; non-zero ids must appear in `face_id_to_entity_ref`. At
  most 65 535 distinct tagged faces per mesh.
- **`anchors`** (optional): `EntityRef → { centroid, area, normal }`. Blocks does not interpret
  them; each hotspot in the response carries the anchor of its face unchanged, so the client can
  re-resolve the face after a topology change.
- **`client_job_id`** (optional): §9.4.

The response states its units (`units`: stress MPa, displacement and position mm, time ms), echoes
how every boundary condition was interpreted with SI values, and includes the confidence report
with `escalation`.

## 11. MCP server

`blocks-mcp` is a stdio MCP server. With `--socket` it drives a running `blocksd`; without, it
embeds its own session. Tools:

`blocks_capabilities`, `blocks_load_geometry`, `blocks_configure_study`, `blocks_solve`,
`blocks_cancel`, `blocks_probe`, `blocks_list_fields`, `blocks_compare`, `blocks_drop_study`,
`blocks_export_study_bundle`, `blocks_export_results`.

- Tool descriptions state units, taken from the capabilities table.
- **Typed schemas.** Every tool declares an `inputSchema` and an `outputSchema`, and returns its
  result as `structuredContent`. The schemas are generated from Rust types
  (`crates/blocks-mcp/src/tools.rs`) with the generator that writes `schemas/` (§9.7); the
  argument types are the structs the server deserialises a call into. `blocks_list_fields` and
  `blocks_export_results` declare the published `study-fields` and `exported-results` schemas
  themselves. Two exceptions: the `inputSchema` of `blocks_load_geometry` and
  `blocks_configure_study` is written by hand for the members that are engine types (geometry
  source, features, settings, material), because those types do not derive a schema; a test
  holds the hand-written parts to the engine types. Results that come from the engine are
  described by mirror types naming the members a client may rely on; a test checks a real
  result of every tool against its `outputSchema`.
- `blocks_solve` sends `notifications/progress` about once a second when the request carries a
  `progressToken`. `progress` is elapsed whole seconds and there is no `total`. When the server
  drives `blocksd`, the daemon job's `progress` object (§9.4) is passed on unchanged in
  `_meta.blocks_progress` and its non-null members are spelled out in the message. With the
  embedded session the same object is built from the engine's progress reports. Nothing is
  estimated in either case.
- A `notifications/cancelled` for an in-flight request cancels the solve, as does `blocks_cancel`
  (in remote mode the cancellation is forwarded to the daemon job).
- **Daemon restarts.** If `blocksd` goes away, the next call reconnects once and retries; while
  it is down every call answers `daemon_unavailable` and the server stays usable. Ids issued
  before the reconnect are refused with `not_found` and a message saying the daemon was
  restarted. A restart *during* a solve ends that call with `daemon_restarted`, stating that the
  solve was lost and what to redo, rather than the new daemon's "unknown job".
- File paths are confined to workspace roots; the default root is the server's working directory.

## 12. Study bundles and the route to Puzzle

**The route from a design to Puzzle is Sprint's native Puzzle-project export.** Blocks has no
part in it and writes nothing that Puzzle reads.

`export_study_bundle` (RPC), `blocks_export_study_bundle` (MCP) and `export_bundle_dir` (CLI study
file) write a **study bundle**: a folder for a person or a script to inspect a result.

| File | Content |
| :--- | :--- |
| `bundle.json` | Manifest: `bundle_kind: "blocks_study_bundle"`, format version, purpose, file list, geometry kind |
| `blocks_estimate.json` | Scalars, hotspots, confidence report, mesh-size suggestions |
| `blocks_fields.vti` | Fields on the voxel grid (VTK ImageData, for ParaView), when `write_vti` is set |
| `blocks_fields.csv` | The same fields, one row per non-empty voxel with a units line, when `write_vti` is set |
| geometry | Either a copy of the source mesh (`kind: "source_copy"`) or `<part>.voxel_proxy.stl` (`kind: "voxel_proxy"`), a blocky surface of the voxelisation that is **not** the designed shape |
| `design.json`, `names.json` | Part and region names, so the folder can be loaded back into Blocks as a `design_package` geometry source |

Nothing imports a study bundle except Blocks itself, as geometry. The earlier "ADR 0101 Design
Package handoff to Puzzle" was never implemented on the Puzzle side and has been retired; the
importer will not be built.

An export refuses a non-empty destination unless `overwrite` is set.

---

## 13. Not implemented / roadmap (as of 2026-12-30)

Everything below was promised by an earlier draft of this specification, or is implied by names
in the code, and **does not exist**. Items are grouped by whether they are still intended. No
dates are attached: none of this is scheduled.

### Dropped — not planned

| Item | Status |
| :--- | :--- |
| Blocks → Puzzle import of an ADR 0101 Design Package | Retired. The route is Sprint's native project export (§12) |
| `blocks-py` (PyO3 wheel) | Not started |
| STEP ingestion (native or via a tessellation helper) | Not started. Sprint tessellates and sends a mesh |
| Remote GPU offload, TLS | Not started. HTTP is plain text, intended for loopback |
| Shared-memory (`mmap`) field transport | Removed; it had no client and was unsafe |
| MessagePack transport | Not started; JSON only |
| Half-precision (`fp16`) LBM storage and in-place ("esoteric-pull" / AA-pattern) streaming | Not started. Storage is two `f32` buffers, 337 B/slot including results (§5), against the 38–42 B the draft claimed |

### Not implemented — still wanted

| Item | Status |
| :--- | :--- |
| Windows support (named pipe IPC, or an HTTP-only build) | `blocksd` refuses to compile off Unix. See the note below |
| Dirty-brick incremental re-solve after a local edit | `BrickGrid::update_dirty_bricks` exists and is exercised by one GPU test, but no solve path calls it; every geometry change rebuilds the grid |
| Cumulant collision operator | Not started; collision is TRT + Smagorinsky |
| Non-reflecting outlet, mass-flow inlet | Not started |
| Fluid symmetry boundary | Not accepted |
| Thermo-structural coupling (thermal strain from a temperature field) | Not started |
| Transient thermal studies through `Session` / the daemon | The solver crate has a transient step; the session does not expose it |
| Buoyancy and thermal radiation in CHT | Not modelled; reported as omitted physics |
| Multi-material parts | Not started. One solid material per study; Sprint verify refuses multi-material scenes |
| Structural symmetry / antisymmetry, acceleration other than gravity, rotation, body temperature | Not accepted; not in the capabilities table |
| Pinned and frictionless supports | Refused by name |
| Eikonal re-distancing of non-distance SDFs | Not started; cut-cell geometry assumes the source returns a true distance near the surface |
| LOBPCG modal solver | Not started; modal is subspace iteration |
| Chebyshev smoothing | Not started; smoothers are Jacobi / block-Jacobi |
| Superconvergent patch recovery (SPR) of stress | Not implemented, although some code comments use the name; stress is averaged to nodes |
| A GPU multigrid V-cycle for the structural solver | Only the operator application runs on the GPU, and only on request |
| GPU memory (VRAM) cap and device-lost recovery | Not started; the memory budget covers engine arrays only |
| Client auto-spawn of the daemon by a library | Not in Blocks; each client starts `blocksd` itself |
| VTU export | Not started. Results are exported as VTI (`export_results`, §9.8), which represents the regular grid exactly |
| Completion percentage for a running solve | `fraction` is reported only for the fluid time stepping, which has a step budget. Every other solver loop reports iteration and residual with `fraction: null` (§9.4) |
| Enforced accuracy and latency gates | Only the single-geometry assertions of §6 exist; there is no latency benchmark |
| macOS signing and notarisation of release binaries | The release workflow has real `codesign` and `notarytool` steps that run when the signing secrets are set (operations guide §12). No secrets are configured, so artifacts are unsigned, and the steps have never run against real Apple credentials |
| Removing the `blocks-engine → blocks-puzzle` dependency | Open |

**Why there is no Windows build.** The daemon's local security rests on POSIX primitives: the
token file, runtime directory and pidfile use owner-only modes, `O_NOFOLLOW` and uid ownership
checks; the instance lock is `flock`; token bytes come from `/dev/urandom`; shutdown uses
`sigaction`; the control plane is a Unix socket with a peer-uid check. An HTTP-only Windows build
needs equivalents for each (ACL-restricted token file, `BCryptGenRandom`, a named mutex, a console
control handler), and none has been written. Gating the Unix code out and shipping what remains
would give a daemon whose bearer token sits in a file with default ACLs, which is worse than no
Windows build. Separately, a Windows build of the workspace could not be checked from the
development machine: cross-checking any crate that depends on `blocks-engine` fails inside the
`fidget` JIT dependency, which assembles for the host architecture. A Windows port therefore needs
a native Windows CI runner before it can be claimed.

---

## Background reading

Documents 01–05 in this folder are a survey of open-source voxel solvers that informed the
design. They describe other projects, not Blocks.
