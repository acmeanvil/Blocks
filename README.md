# Blocks — inline voxel engineering analysis engine

Blocks is a Rust workspace for fast, approximate ("is this design in the ballpark?") engineering
analysis on voxel grids built directly from implicit SDFs or triangle meshes: linear-static
structural, steady thermal, lattice-Boltzmann fluid flow and conjugate heat transfer. It is used
from **Sprint** (explicit B-Rep CAD) over a local daemon and from **Clay** (implicit CAD) as a
library, and it also ships an MCP server for AI agents.

The repository additionally contains the open-source landscape survey that informed the design
([below](#open-source-landscape-survey-documents)).

> **Status.** Pre-1.0. The design goal is a **50 ms – 2 s** answer within **±20 %**. That goal is
> not enforced: there is no latency benchmark, and accuracy is asserted only on a handful of
> canonical cases ([measured figures](docs/06-architecture-specification.md#6-solvers-and-measured-accuracy)).
> Treat results as estimates and read the `ConfidenceReport` returned with every solve.

## Workspace

| Crate | What it is |
| :--- | :--- |
| `blocks-core` | IR: study spec, features, materials, confidence report, errors, capabilities table |
| `blocks-geometry` | Geometry sources: Fidget/Rhai SDFs, indexed / STL / 3MF meshes, primitives |
| `blocks-grid` | `8³` brick-sparse voxel grid, cut-cell classification, region tags |
| `blocks-gpu` | `wgpu` compute backend, CPU backend, dense coarse-grid solver |
| `blocks-solid`, `blocks-thermal`, `blocks-fluid`, `blocks-cht` | The solvers |
| `blocks-engine` | `Session`: load geometry → configure study → solve → probe / compare / export |
| `blocks-puzzle` | Study-bundle writer, design-package reader (geometry input), strict Sprint manifest translator. The name is historical |
| `blocksd` | The daemon: same-user Unix socket (JSON-RPC 2.0) + authenticated loopback HTTP |
| `blocks-mcp` | MCP stdio server (9 tools) |
| `blocks-cli` | `blocks` binary: `info`, `solve`, `check-package`, `mcp`, `serve` |

```sh
cargo build --release --locked -p blocksd -p blocks-mcp -p blocks-cli   # the three binaries
cargo test --workspace
```

Release binaries for macOS arm64 and Linux x86_64 are built by
`.github/workflows/release-binaries.yml` and uploaded as workflow artifacts. They are unsigned and
not notarised. Blocks builds on macOS and Linux only.

## Running the daemon

```sh
blocksd                                   # or: blocks serve   (the same implementation)
blocksd --workspace-root ~/cad/project    # allow file-path sources and exports in that tree
blocksd --help
```

On start `blocksd` logs one JSON line (`"event":"daemon_ready"`) to stderr with the socket path,
HTTP address and token-file path. **[docs/operations.md](docs/operations.md)** covers flags, the
token file, workspace roots, logs, metrics and troubleshooting.

**Security model (local, single user), in brief:**

- **HTTP** binds `127.0.0.1:27184`. Every route except `GET /v1/live` requires
  `Authorization: Bearer <token>`; the token is random per launch and written mode 0600 to
  `<runtime dir>/http-token`. Requests with a foreign `Host`, any `Origin` header, or a non-JSON
  `POST` body are refused. A non-loopback bind requires `--allow-remote` and is plain text.
- **Unix socket** `<runtime dir>/blocks.sock`, mode 0600, with a peer-uid check.
- **File paths from clients** are refused unless inside a `--workspace-root`. The default is no
  roots. `blocks-mcp` / `blocks mcp` default the root to their working directory.

## API (version 3)

**HTTP routes:** `GET /v1/live`, `GET /v1/health`, `GET /v1/capabilities`, `GET /v1/metrics`,
`POST /v1/rpc` (JSON-RPC), `POST /v1/sprint/verify`, `DELETE /v1/studies/<id>`,
`DELETE /v1/models/<id>`, `GET /v1/fields/<study_id>` (which result fields a study has),
`GET /v1/fields/<study_id>/<field>` (one field as raw `f32`), and the job API
`POST /v1/jobs` → `GET /v1/jobs/<id>` → `GET /v1/jobs/<id>/result?wait_ms=N` /
`POST /v1/jobs/<id>/cancel`. `POST /v1/jobs` accepts an optional `client_job_id`, so the
client can choose the id it polls and cancels by.

- `GET /v1/capabilities` is the single table of what the engine accepts (physics, features, value
  keys and units, solver options, geometry sources, the Sprint manifest vocabulary). Build client
  UI from it; `/v1/health` carries a `capabilities_hash` to cache against.
- `POST /v1/sprint/verify` accepts manifest schema **0.2** only: boundary conditions carry `kind`,
  `units` is mandatory, unknown keys are refused. An optional `client_job_id` makes the call
  cancellable with `POST /v1/jobs/<client_job_id>/cancel`.
- Errors are JSON `{"error_code", "message", ...}` with a matching HTTP status. Branch on
  `error_code`. The table is in
  [the specification, §9.6](docs/06-architecture-specification.md#96-errors).
- **Result fields.** `/v1/capabilities` lists `result_fields` (name, unit, scalar or vector,
  label) per physics; read field names from there. Every listed field (stress, displacement,
  safety factor, mode shapes, temperature, heat flux, velocity, pressure) is served as a volume
  when the study has it; vectors are three interleaved components per voxel. Probe returns every field at a point with its
  unit. `export_results` (RPC), `blocks_export_results` (MCP) and
  `blocks solve <file> --export-results <dir>` (CLI) write all fields of a study to a VTK
  ImageData file with units recorded. Encoding and the list of fields served today:
  [specification §9.8](docs/06-architecture-specification.md#98-result-fields).
- **Job progress.** Job status carries `progress: {phase, iteration, max_iterations, residual,
  fraction}`; a number the solver did not report is `null`, never estimated.
- JSON Schemas for the verify request and response, error body, job status, result fields, field
  listing and results export are generated from the Rust types into [`schemas/`](schemas/);
  `cargo test -p blocksd --test schemas` fails when they are stale.

**MCP tools:** `blocks_capabilities`, `blocks_load_geometry`, `blocks_configure_study`,
`blocks_solve` (progress notifications, cancellable), `blocks_cancel`, `blocks_probe`,
`blocks_list_fields`, `blocks_compare`, `blocks_drop_study`, `blocks_export_study_bundle`,
`blocks_export_results`. Every tool declares typed input and output schemas.

## Getting a design into Puzzle

Use **Sprint's native Puzzle-project export**. Blocks writes nothing that Puzzle imports.

`export_study_bundle` / `blocks_export_study_bundle` write a *study bundle*: a folder with the
estimate (JSON), the fields (VTI for ParaView, and CSV) and the geometry, for a person or a script
to inspect. When the geometry in it is a voxelised stand-in it is labelled `voxel_proxy`. The
earlier plan to import such a folder into Puzzle as an "ADR 0101 Design Package" was retired and
the importer will not be built.

## Known limitations

- **Sprint verify is linear-static, single-material only.** Unsupported boundary-condition kinds
  (`pinned_support`, `frictionless_support`), missing materials and multi-material scenes are
  refused with an error naming the offender; nothing is approximated silently.
- **Fluid results may use a raised viscosity.** On a coarse grid the solver keeps the cell
  Reynolds number at or below 20 and reports the ratio of simulated to physical viscosity; above
  1.5× the result carries an `artificial_viscosity` warning.
- **Thin, non-grid-aligned walls** are the weak case for the default structural solver (35 % off on
  the in-repo 3.57-voxel beam; 16 % with `enable_agfem` + `enable_sbm`).
- **Every geometry edit rebuilds the grid.** There is no incremental re-solve.
- **Results are evicted** least-recently-used when the session exceeds its memory budget; an
  evicted study answers `not_solved`. Models and studies otherwise live until dropped or the
  daemon exits (idle timeout 15 min by default).
- **A completion percentage exists only for fluid time stepping.** A running solve reports its
  phase, iteration and residual; `fraction` is `null` for every loop without a fixed step count.
- **Release binaries are unsigned** unless the signing secrets are configured
  ([operations §12](docs/operations.md#12-release-artifacts-and-signing)).
- **macOS and Linux only.** `blocksd` refuses to compile elsewhere.

Everything an earlier specification promised that does not exist is listed in
[§13 of the specification](docs/06-architecture-specification.md#13-not-implemented--roadmap-as-of-2026-12-30).

---

## Documentation

- **[06 — Blocks Architecture Specification](docs/06-architecture-specification.md)** — what the
  code does today: process model, authentication, job API, limits, error codes, capabilities, what
  each solver does and its measured accuracy on the in-repo benchmarks, memory per voxel, and a
  dated list of what is not implemented.
- **[Operations](docs/operations.md)** — running and troubleshooting the daemon; result export;
  release archives, SBOM and signing; CI.

## Open-Source Voxel Solver Landscape Survey

The survey covers the open-source ecosystem of **voxel solvers, sparse volumetric data structures, and unfitted/immersed discretization libraries** suitable for engineering analysis, around a unified voxel-native architecture:
- **Structural & Thermal Physics:** Matrix-free **Geometric Multigrid (GMG)** on uniform or octree voxel grids.
- **Fluid Dynamics:** **Lattice Boltzmann Method (LBM)** on uniform or block-structured octree grids.
- **Geometry Representation:** Implicit **Signed Distance Fields (SDFs)** and **Sparse Voxel Octrees (SVOs)** / wide-branching sparse trees (VDB, SPGrid, Morton/Hilbert octree forests).
- **Boundary Fidelity:** **Cut-Cell**, **Immersed Boundary (IB)**, **Finite Cell Method (FCM)**, **CutFEM**, and **Shifted Boundary Method (SBM)** to eliminate voxel staircasing errors without body-fitted meshing.

### Open-Source Landscape Survey Documents

1. **[01 — Matrix-Free Geometric Multigrid (GMG) Solvers](docs/01-matrix-free-gmg-solvers.md)**
   Solver architecture for structural mechanics and heat conduction on uniform/octree voxel grids; library survey (`deal.II`, `MFEM`, `libCEED`, `AMReX`, `hypre`, `Dendro`, `spgrid_topo_opt`, `TOP3D_XL`, `GMGS-3D`, `TOF3D`, `PyTopo3D`, `TopOpt-in-OpenMP-Multi-GPU`, `VoxelFEM`, `NVIDIA Warp`, `Taichi`, `MuSpectre`, `frankensim`).
2. **[02 — Lattice Boltzmann Method (LBM) Fluid Solvers](docs/02-lbm-fluid-solvers.md)**
   Collision/streaming architectures, octree AMR, curved-wall / immersed boundary treatments, thermal/CHT extensions; library survey (`waLBerla`, `OpenLB`, `Palabos`, `FluidX3D`, `XLB`, `VirtualFluids`, `Musubi`, `TCLB`, `LBPM`, `Lettuce`, `Taichi-LBM3D`, `Sailfish`).
3. **[03 — Implicit SDFs, Sparse Voxel Octrees (SVOs), and Sparse Grids](docs/03-sdf-svo-sparse-grids.md)**
   Memory layouts and GPU traversal trade-offs across SVOs, VDB, SPGrid, and distributed octree forests; library survey (`OpenVDB`, `NanoVDB`, `fVDB`, `PicoGK`, `libfive`, `fidget`, `SPGrid`, `p4est`, `t8code`, `Taichi` SNode, `NVIDIA Warp`, `charlies_voxel_octree`, `GVDB`).
4. **[04 — Cut-Cell, Immersed Boundary, and Finite Cell Method (FCM)](docs/04-cut-cell-immersed-boundary-fcm.md)**
   Overcoming voxel staircasing, sub-cell quadrature, small-cut stabilization, Nitsche boundary enforcement, and GMG compatibility; library survey (`deal.II NonMatching`, `MLHP`, `Nutils`, `ngsxfem`, `GridapEmbedded`, `AMReX EB`, `IBAMR`, `MFEM` SBM, `Fieldcraft`).
5. **[05 — Reference Architecture, Coupling, and License Matrix](docs/05-reference-architecture-and-coupling.md)**
   How to combine SDF/SVO + Cut-Cell/FCM + Matrix-Free GMG + LBM for coupled CHT/FSI (`preCICE` vs shared-grid coupling), MIT license compatibility analysis, and recommended build-vs-integrate stacks.

---

## Executive Landscape Matrix

| Pillar | Top Production / HPC Libraries | Top GPU-Native / Modern Libraries | Top Academic / Prototype References | Primary Gap in Open Source |
| :--- | :--- | :--- | :--- | :--- |
| **Matrix-Free GMG (Structural / Thermal)** | `deal.II`, `MFEM` + `libCEED`, `AMReX` (MLMG), `hypre` (PFMG) | `MFEM`+`libCEED`, `AMReX`, `NVIDIA Warp` (`warp.fem`), `PyTopo3D`, `TOF3D` | `spgrid_topo_opt`, `TOP3D_XL`, `GMGS-3D`, `Dendro` | Permissively licensed, GPU-native **octree** matrix-free GMG tailored specifically to **cut-cell elasticity** |
| **LBM Fluids** | `waLBerla`, `OpenLB`, `Palabos`, `VirtualFluids` | `FluidX3D` *(non-commercial)*, `XLB` (JAX/Warp), `waLBerla` (`lbmpy`), `OpenLB` | `Musubi`, `TCLB`, `Lettuce`, `Taichi-LBM3D` | Permissively licensed (MIT/Apache/BSD) C++/GPU LBM with **native octree AMR + CHT** (most HPC LBM codes are GPL/AGPL) |
| **SDF / SVO / Sparse Grids** | `OpenVDB`, `NanoVDB`, `p4est`, `t8code`, `AMReX` | `NanoVDB`, `fVDB`, `NVIDIA Warp`, `Taichi`, `fidget` (JIT) | `PicoGK`, `libfive`, `SPGrid`, `charlies_voxel_octree` | Direct, zero-copy bridge from **implicit SDF/VDB geometry** to **2:1 balanced PDE octree solvers** |
| **Cut-Cell / IBM / FCM** | `deal.II` (`NonMatching`), `AMReX` (EB), `ngsxfem`, `IBAMR` | `AMReX` (EB, FVM), `deal.II` (evolving GPU matrix-free CutFEM) | `MLHP`, `Nutils`, `GridapEmbedded`, `Fieldcraft` | GPU-accelerated **high-order FCM/CutFEM with robust GMG preconditioning** for structural mechanics |
| **Multiphysics Coupling** | `preCICE` (LGPL-3.0) | Custom shared-grid GPU kernels (Warp/Taichi/CUDA) | `MUI` | Tight shared-voxel **CHT / FSI** without surface-remapping overhead |

---

## Key Architectural Takeaways

1. **No single open-source library covers the full stack.** The closest unified building blocks are **AMReX** (BSD-3: GPU block-structured AMR + MLMG + SDF Embedded Boundary cut-cells, though FVM-oriented rather than structural FEM/LBM), **deal.II** (LGPL/Apache-2.0: world-class matrix-free GMG on `p4est` octrees + CutFEM, though CPU-first with evolving GPU support and no native LBM), and **NVIDIA Warp + XLB** (Apache-2.0: GPU NanoVDB sparse grids + `warp.fem` + GPU LBM, though lacking off-the-shelf high-order CutFEM + octree GMG).
2. **Licensing is a first-order architectural constraint.** Because `Blocks` is **MIT-licensed**, copyleft dependencies must be carefully isolated or avoided:
   - **Permissive (MIT / BSD / Apache-2.0):** `MFEM`, `libCEED`, `AMReX`, `hypre`, `MLHP`, `Nutils`, `GridapEmbedded`, `IBAMR`, `XLB`, `Musubi` (core), `Dendro-5`, `NVIDIA Warp`, `Taichi`, `PicoGK`, `NanoVDB`/`OpenVDB` (MPL-2.0 file-level weak copyleft), `fidget` (MPL-2.0), `deal.II` (dual Apache-2.0 with LLVM exception — note `p4est` dependency is GPLv2!).
   - **Strong Copyleft / Restricted:** `waLBerla` (GPLv3), `OpenLB` (GPLv2), `Palabos` (AGPLv3), `VirtualFluids` (GPLv3), `TCLB` (GPLv3), `p4est`/`t8code` (GPLv2), `FluidX3D` (non-commercial source-available — **unusable for commercial engineering**).
3. **Memory layout dictates performance more than FLOPs.** Both Matrix-Free GMG (especially low-order Q1 Hex8) and LBM are **memory-bandwidth bound** on modern GPUs and CPUs. Wide-branching block-sparse structures (VDB `8^3`–`16^3` bricks, SPGrid 4KB pages, AMReX `MultiFab` boxes) vastly outperform pointer-chasing 2x2x2 SVOs for PDE stencil sweeps.
4. **Cut-Cell / FCM + Matrix-Free GMG requires specialized stabilization.** Naive cut-cell stiffness matrices become arbitrarily ill-conditioned as cut volume fraction $\to 0$, breaking standard Jacobi/Chebyshev GMG smoothers. Engineering-grade voxel structural solvers must pair cut-cell quadrature with **Ghost Penalty stabilization** (CutFEM), **Cell Aggregation** (AgFEM), **Shifted Boundary Method (SBM)**, or **fictitious-domain $\alpha$-stabilization + specialized block/Schwarz smoothers** (FCM).
