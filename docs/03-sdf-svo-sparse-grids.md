# 03 — Implicit SDFs, Sparse Voxel Octrees (SVOs), and Sparse Grid Libraries

## 1. Architectural Foundations

A voxel engineering solver is only as fast and accurate as its underlying **geometry representation** and **spatial data structure**. Representing engineering geometry with an **Implicit Signed Distance Field (SDF)**—where $\phi(\mathbf{x}) < 0$ inside the solid, $\phi(\mathbf{x}) > 0$ in void/fluid, and $\phi(\mathbf{x}) = 0$ on the exact boundary with $|\nabla \phi| = 1$—provides critical advantages for both structural/thermal GMG and LBM:
- **Exact Sub-Voxel Surface Queries:** Cut-cell integration (FCM/CutFEM), LBM curved-wall distances ($q$-values), and surface normals ($\mathbf{n} = \nabla \phi$) are computed analytically or via trilinear/tricubic SDF interpolation without watertight mesh-repair headaches.
- **Robust Booleans & Parametric Design:** Union, intersection, subtraction, offsetting, fillets, and TPMS/gyroid lattices are simple scalar operations on $\phi(\mathbf{x})$—never failing on self-intersecting B-rep trims.

However, storing a dense 3D grid at engineering resolution (e.g., $2048^3 = 8.6\text{B}$ voxels) is infeasible for thin shells, trusses, or sparse fluid domains. Four distinct sparse spatial data structures dominate the open-source landscape:

### Comparison of Sparse Spatial Data Structures

| Data Structure | Tree / Layout Topology | Random Access | Stencil / PDE Bandwidth | Dynamic Topology (GPU) | Best Engineering Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Classic SVO (Sparse Voxel Octree)** | Binary per axis ($2 \times 2 \times 2$ branching, deep tree of depth 8–12) | $O(\log N)$ pointer-chasing | **Poor** (high divergence, poor cache lines for 27-point stencils) | Moderate (pool allocators) | Ray tracing, collision detection, adaptive **sub-cell quadrature** inside cut cells |
| **VDB Tree (`OpenVDB` / `NanoVDB`)** | Wide, shallow B+ tree (typically root $\to 32^3 \to 16^3 \to 8^3$ dense leaf bricks) | Amortized $O(1)$ with accessor caching | **High** (dense $8^3$ leaves fit in cache/shared memory) | Good (CPU OpenVDB; GPU dynamic rebuilds in modern NanoVDB) | Narrow-band **SDF storage**, CSG, sparse volume geometry, GPU `warp.fem` grids |
| **SPGrid (Sparse Paged Grid)** | Virtual memory address space mapped to 4KB OS hardware pages ($4 \times 4 \times 8$ blocks) | Hardware TLB $O(1)$ via Morton-bit interleaving | **Very High** (zero software tree traversal; ideal for AVX/SIMD) | Fast on CPU (`mmap` page fault); **not portable to GPUs** | CPU workstation billion-voxel matrix-free GMG (`spgrid_topo_opt`) |
| **Linearized Octree Forest / Block AMR** (`p4est`, `t8code`, `Dendro`, `AMReX`) | 2:1 balanced octree leaves sorted by Morton/Hilbert SFC, or uniform `MultiFab` boxes | $O(\log N)$ or direct box-index $O(1)$ | **Highest** (contiguous array sweeps, halo exchanges, MPI+GPU native) | Fast regridding & load balancing across MPI ranks | **Primary PDE solver mesh** for distributed GMG and AMR-LBM |

> **Architectural Insight:** A high-performance voxel engineering engine rarely uses a classic $2 \times 2 \times 2$ pointer-based SVO for the **PDE solve** itself. Instead, it uses **functional SDFs or VDB** for geometry/level-set authoring and **block-sparse bricks (`NanoVDB` $8^3$ leaves, `AMReX` boxes, or SFC-linearized octrees)** for memory-coalesced GPU/CPU matrix-free GMG and LBM sweeps—reserving classic octrees for **local cut-cell sub-division quadrature** and **spatial adaptivity metadata**.

---

## 2. Open-Source Library Survey

### 2.1 Sparse Volumetric Grids & VDB Ecosystem

#### **OpenVDB**
- **Repository:** [github.com/AcademySoftwareFoundation/openvdb](https://github.com/AcademySoftwareFoundation/openvdb)
- **Language / Backends:** C++17 (Python bindings `pyopenvdb`); CPU multi-threaded (TBB)
- **License:** **MPL-2.0** (weak file-level copyleft; commercial-friendly)
- **Domains Covered:** Narrow-band SDF/level-set geometry modeling, CSG Booleans, morphological offsetting/filtering, mesh-to-SDF voxelization, marching cubes/dual contouring, sparse volume I/O (`.vdb`).
- **Strengths:**
  - Undisputed industry standard (ASWF) for sparse narrow-band SDF manipulation, Boolean operations, and fast-sweeping SDF reconstruction.
  - Shallow wide-branching tree (`5-4-3` configuration: $32^3$, $16^3$, $8^3$ leaves) gives dramatically better cache performance than classic $2^3$ SVOs.
  - Massive ecosystem tooling (Blender, Houdini, ParaView, PicoGK, NVIDIA Omniverse).
- **Weaknesses:**
  - CPU-oriented dynamic tree structure; pointer-heavy internals are not directly GPU-executable.
  - Designed for uniform-voxel-size narrow bands rather than multi-resolution 2:1 balanced PDE octree meshes (lacks native hanging-node FEM/AMR operators).

#### **NanoVDB (+ fVDB)**
- **Repository:** Bundled in `AcademySoftwareFoundation/openvdb` (`nanovdb/`) | [github.com/AcademySoftwareFoundation/openvdb](https://github.com/AcademySoftwareFoundation/openvdb) (`fvdb` / NVIDIA `fVDB`)
- **Language / Backends:** Header-only C++/CUDA/OpenCL/GLSL/HLSL (NanoVDB); PyTorch+CUDA (fVDB)
- **License:** **MPL-2.0** (NanoVDB) / **Apache-2.0** (fVDB components)
- **Domains Covered:** GPU SDF queries, ray-marching, sparse volume rendering, GPU sparse PDE grids (via NVIDIA Warp), 3D deep learning & differentiable volumetric fields (`fVDB`).
- **Strengths:**
  - Linearizes OpenVDB trees into a single contiguous, zero-pointer GPU buffer with minimal dependencies (header-only).
  - Supports **in-place GPU dynamic topology construction/rebuilding** in recent releases (enabling evolving boundaries, topology optimization, and moving-interface LBM/FEM on GPU).
  - `fVDB` brings differentiable sparse convolutions and hierarchical ray-casting (HDDA) to PyTorch for AI-assisted engineering surrogates.
- **Weaknesses:**
  - Still a uniform leaf-resolution sparse grid (not a multi-level adaptive octree PDE mesh).
  - Requires custom kernels for finite-element assembly, multigrid restriction/prolongation, or LBM streaming.

#### **PicoGK (LEAP 71)**
- **Repository:** [github.com/leap71/PicoGK](https://github.com/leap71/PicoGK)
- **Language / Backends:** C# frontend + C++ core wrapping OpenVDB; CPU
- **License:** **Apache-2.0**
- **Domains Covered:** Code-driven computational engineering geometry (rocket engines, conformal heat exchangers, lattice structures, turbomachinery, additive manufacturing).
- **Architecture:** Compact geometry kernel built directly on OpenVDB sparse voxel SDF fields, exposing clean engineering primitives (lattice beams, implicit fields, conformal offsets, Booleans, STL export).
- **Strengths:**
  - Proven in real aerospace/thermal hardware design; demonstrates how voxel/SDF kernels replace brittle B-rep CAD for complex generative engineering.
  - Very clean, lightweight API under Apache-2.0.
- **Weaknesses:**
  - **Geometry kernel only**—contains no physics solvers (no FEA/GMG/LBM).
  - Primary API is C#/.NET (though the underlying C++ OpenVDB bridge can be studied or wrapped).

---

### 2.2 Functional Implicit SDF Kernels (F-Rep & Interval Arithmetic)

#### **fidget** *(and its C++ predecessor **libfive**)*
- **Repositories:** [github.com/mkeeter/fidget](https://github.com/mkeeter/fidget) (Rust) | [github.com/libfive/libfive](https://github.com/libfive/libfive) (C++)
- **Language / Backends:** Rust (`fidget`: x86_64/AArch64 JIT compiler + VM + WebAssembly); C++ (`libfive`)
- **License:** **MPL-2.0** (`fidget` and `libfive` core libraries)
- **Domains Covered:** Exact analytical/functional implicit solid modeling (F-Rep / SDF expression trees), octree spatial pruning via interval arithmetic, Manifold Dual Contouring meshing.
- **Architecture:** Compiles arbitrary math expression DAGs $f(x,y,z)$ into native JIT machine code with **interval arithmetic** and **tape simplification**—pruning entire empty/full octree branches in nanoseconds without ever sampling interior voxels.
- **Strengths:**
  - **Exact analytical SDF evaluation** at arbitrary sub-voxel quadrature points (critical for high-order Finite Cell Method / CutFEM and exact LBM curved-wall distances—no grid-discretized SDF aliasing!).
  - Interval-arithmetic octree culling identifies **active cut cells** (`0 ∈ [min, max]`) orders of magnitude faster than point-by-point sampling.
  - `fidget` is pure, modern Rust with native ARM64 (Apple Silicon) and x86_64 JIT compilation.
- **Weaknesses:**
  - CPU JIT-focused (no native CUDA/GPU expression-tape JIT out of the box, though VM tapes can be ported to GPU shaders).
  - Evaluating deep CSG trees with hundreds of thousands of primitives (e.g., dense voxelized scans or complex lattices) requires spatial acceleration (BVH/VDB baking) because global tape evaluation scales with tree size.

---

### 2.3 Sparse Voxel Octrees (SVOs) & Virtual-Memory Grids

#### **SPGrid (Sparse Paged Grid)**
- **Repository:** [github.com/sifakis/SPGrid](https://github.com/sifakis/SPGrid) (and integrated in `yuanming-hu/spgrid_topo_opt`)
- **Language / Backends:** C++; x86_64 CPU (Linux/macOS `mmap` virtual memory + AVX/SIMD)
- **License:** MIT / BSD-style academic
- **Domains Covered:** Sparse uniform-grid PDEs (elasticity GMG, MPM, smoke/fluid simulation, narrow-band topology optimization).
- **Strengths:**
  - Zero software pointer chasing—leverages CPU MMU/TLB hardware page tables to allocate only touched 4KB voxel blocks while preserving dense-like stencil arithmetic.
  - Extraordinary memory efficiency and bandwidth for CPU matrix-free GMG.
- **Weaknesses:**
  - Fundamentally tied to OS CPU virtual memory paging; **does not translate to GPUs** (where NanoVDB, Taichi SNode, or hash-table brick pools are used instead).
  - Limited active upstream maintenance.

#### **Charlie's Voxel Octree (`charlies_voxel_octree`) & Classic SVOs**
- **Repository:** [github.com/CharlieCallahan/charlies_voxel_octree](https://github.com/CharlieCallahan/charlies_voxel_octree)
- **Language / Backends:** C++ / OpenCL (uses `tinyBVH`)
- **License:** Permissive open-source (check repo)
- **Domains Covered:** Fast GPU mesh-to-SVO voxelization, bit-packed leaf occupancy, inside/outside/intersecting spatial classification, real-time ray tracing.
- **Strengths:**
  - Compact bit-packed SVO representation and fast OpenCL voxelization classifying cells into interior/exterior/cut states.
  - Good blueprint for GPU geometry-classification frontends feeding an unfitted solver.
- **Weaknesses:**
  - Graphics/occupancy-oriented rather than floating-point PDE storage; pointer-chasing SVO layout is suboptimal for 27-point FEM or D3Q19 LBM stencils without unpacking into bricks.

#### **NVIDIA GVDB Voxels** *(Legacy / Historical)*
- **Repository:** [github.com/NVIDIA/gvdb-voxels](https://github.com/NVIDIA/gvdb-voxels)
- **License:** BSD-3-Clause
- **Notes:** Pioneered GPU-native dynamic VDB brick pools for ray tracing and fluid simulation, but is now largely **superseded by NanoVDB + NVIDIA Warp** for active development.

---

### 2.4 Distributed Forest-of-Octrees & Block-AMR Mesh Backends

#### **`p4est` and `t8code`**
- **Repositories:** [github.com/cburstedde/p4est](https://github.com/cburstedde/p4est) | [github.com/DLR-AMR/t8code](https://github.com/DLR-AMR/t8code)
- **Language / Backends:** C / C++; MPI (CPU distributed memory)
- **License:** **GPL-2.0** (`p4est`), **GPL-2.0+** (`t8code`)
- **Domains Covered:** Massively parallel 2:1 balanced adaptive octree (and hybrid element in `t8code`) mesh management for PDE solvers (backbone of `deal.II`, `PETSc DMForest`, `MFEM` optional AMR).
- **Strengths:**
  - Unmatched scalability (tested to millions of MPI ranks) for dynamic adaptive refinement, 2:1 balancing, ghost-layer exchange, and Morton space-filling-curve partitioning.
- **Weaknesses:**
  - **GPL-2.0 license** blocks permissive/commercial integration without separate licensing.
  - CPU/MPI metadata management (mesh topology updates happen on CPU, even when PDE kernels run on GPUs).

#### **AMReX (`BoxArray` / `MultiFab`) & `Dendro` (SFC Octree)**
- **AMReX** (BSD-3-Clause): Block-structured Cartesian AMR grids (`BoxArray`) with native GPU memory management (`CUDA`/`HIP`/`SYCL`), ideal for both MLMG and cut-cell EB.
- **Dendro** (MIT): Distributed Hilbert/Morton 2:1 balanced octree forest without GPL dependencies (see [01-matrix-free-gmg-solvers.md](01-matrix-free-gmg-solvers.md)).

---

## 3. Comparative Summary Table

| Library | Data Structure | Analytical SDF | GPU Native | Dynamic Updates | PDE Stencil Efficiency | License |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **OpenVDB** | Wide VDB tree (`32-16-8`) | Grid-sampled | No (CPU) | High (CPU) | High (CPU) | MPL-2.0 |
| **NanoVDB** | Linearized VDB tree | Grid-sampled | **Yes (CUDA/OCL)** | Medium–High (in-place) | High (GPU bricks) | MPL-2.0 |
| **fVDB** | PyTorch + NanoVDB | Grid-sampled | **Yes (CUDA)** | High | High (ML/sparse conv) | Apache-2.0 / MPL-2.0 |
| **PicoGK** | OpenVDB wrapper | Field $\to$ VDB | No (CPU) | High (CPU) | N/A (Geometry) | Apache-2.0 |
| **fidget / libfive** | Expression DAG + Octree | **Exact (Interval JIT)** | No (CPU JIT) | Instant (functional) | N/A (Query/Cut-cell) | MPL-2.0 |
| **SPGrid** | Virtual-Memory 4KB Pages | No | **No (CPU MMU)** | High (CPU) | **Very High (AVX)** | MIT / BSD |
| **p4est / t8code** | SFC Octree Forest | No | Metadata on CPU | **Very High (MPI)** | High (solver-backed) | **GPL-2.0** |
| **AMReX** | Block-Structured AMR | SDF $\to$ EB Cut-Cell | **Yes (All GPUs)** | High | **Very High** | BSD-3-Clause |
| **Taichi SNode** | Programmable Sparse Tree | Custom | **Yes (All GPUs)** | High | High | Apache-2.0 |
| **NVIDIA Warp** | `wp.Volume` (NanoVDB) | Custom / Grid | **Yes (CUDA)** | High (`rebuildable`) | High | Apache-2.0 |
