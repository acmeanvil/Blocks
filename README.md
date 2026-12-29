# Blocks — Open-Source Voxel Solver Landscape Survey

This repository contains a technical survey of the open-source ecosystem of **voxel solvers, sparse volumetric data structures, and unfitted/immersed discretization libraries** suitable for engineering analysis.

The survey focuses on a unified voxel-native engineering architecture:
- **Structural & Thermal Physics:** Matrix-free **Geometric Multigrid (GMG)** on uniform or octree voxel grids.
- **Fluid Dynamics:** **Lattice Boltzmann Method (LBM)** on uniform or block-structured octree grids.
- **Geometry Representation:** Implicit **Signed Distance Fields (SDFs)** and **Sparse Voxel Octrees (SVOs)** / wide-branching sparse trees (VDB, SPGrid, Morton/Hilbert octree forests).
- **Boundary Fidelity:** **Cut-Cell**, **Immersed Boundary (IB)**, **Finite Cell Method (FCM)**, **CutFEM**, and **Shifted Boundary Method (SBM)** to eliminate voxel staircasing errors without body-fitted meshing.

---

## Documentation

### Architecture Specification
- **[06 — Blocks Architecture Specification](docs/06-architecture-specification.md)**
  Full design for the near-instant (**50 ms – 2 s**, **±20% accuracy**) inline engineering engine co-developed with **Sprint** (user-driven, AI-aided explicit B-Rep CAD) and **Clay** (AI-driven implicit/explicit CAD): `blocks-engine` library core + `blocksd` daemon (`mmap` shm + HTTP/IPC + MCP), dual `GeometrySource` (Fidget SDF + Sprint `face_pick_id` / STL / 3MF / STEP), shared `8³` brick-sparse `wgpu`/CPU backbone, parallel Track A (Condensed-Q1 `C3D8I` Structural & Thermal GMG) and Track B (D3Q19 Streaming LBM & CHT), `ConfidenceReport`, and the zero-reentry **Puzzle ADR 0101** handoff contract.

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
