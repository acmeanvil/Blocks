# 01 — Matrix-Free Geometric Multigrid (GMG) Voxel Solvers (Structural & Thermal)

## 1. Architectural Foundations

For engineering analysis of steady/transient heat conduction and linear/nonlinear solid mechanics on voxel grids (10M–1B+ elements), traditional sparse-matrix assembly (CSR/BSR) hits a hard memory wall. A 3D Q1 (8-node hexahedral) linear elasticity stiffness matrix has 27-node connectivity with $3 \times 3$ blocks (243 doubles $\approx 1.94\text{ KB}$ per node), consuming ~194 GB of RAM at $100\text{M}$ nodes before even storing a preconditioner.

**Matrix-Free Geometric Multigrid (GMG)** eliminates global matrix storage by evaluating the operator action $\mathbf{y} = \mathbf{K}\mathbf{u}$ on the fly and using a hierarchy of coarser grids to achieve $O(N)$ solver complexity.

### Core Architectural Trade-Offs

| Design Axis | Uniform Voxel Grid | Octree / Block-Structured AMR Grid |
| :--- | :--- | :--- |
| **Element Operator** | Single reference element stiffness $\mathbf{K}_e$ scaled by per-voxel scalar $\rho_e$ (isotropic) or tensor $\mathbf{C}_e$. Extreme throughput via stencil fusion or element-by-element register blocking. | Sum-factorization (high-order $Q_p$, $p \ge 2$) or batched element kernels; hanging-node constraints must be applied symmetrically ($C^T K C$) across refinement interfaces. |
| **Memory Layout** | Dense 3D arrays or block-sparse bricks (SPGrid, VDB leaves, AMReX boxes). Predictable coalesced GPU access. | Space-filling curves (Morton/Hilbert) over 2:1 balanced octrees (`p4est`, `Dendro`) or nested uniform patches (`AMReX`). |
| **Smoothers** | Weighted Jacobi, Chebyshev polynomials of Jacobi (ideal for GPUs: zero data dependencies, symmetric), Red-Black / 8-Color Gauss-Seidel, or line/plane smoothers for anisotropy. | Chebyshev-Jacobi on patches/cells; **patch/vertex-star Schwarz smoothers** needed for high-order $p$ or cut-cell/high-contrast robustness. |
| **Coarsening Strategy** | Rediscretized geometric coarsening ($h \to 2h$) or **non-dyadic Galerkin coarsening** ($R K P$) stored matrix-free or assembled only on coarse levels. | **Global coarsening** (coarsen all cells simultaneously) vs **local smoothing** (level-by-level on AMR tree); global coarsening scales better on GPUs and parallel octrees. |
| **Coarse-Grid Solve** | Direct sparse solver (CHOLMOD/UMFPACK/SuperLU) or Algebraic Multigrid (AMG / BoomerAMG) once DOFs drop below ~$10^4$–$10^5$. | Distributed AMG (hypre BoomerAMG) or replicated direct solver on MPI rank 0. |
| **Mixed Precision** | Single-precision (`fp32`) or `fp16` V-cycle preconditioner inside a `fp64` outer PCG loop cuts memory bandwidth by ~2× with full `fp64` residual accuracy. | Same mixed-precision outer-Krylov / inner-GMG strategy works well (`deal.II`, `spgrid_topo_opt`). |
| **High-Contrast / Void Pitfall** | Topology optimization & voxelized solids exhibit $10^6$–$10^9$ stiffness jumps (solid vs void). Naive rediscretized GMG stalls; requires **Galerkin coarse operators** or **active-set sparse grids** (skipping void completely). | Active-domain octrees avoid void entirely, but cut-cells and thin walls spanning coarse levels still require Galerkin coarsening or algebraic coarse-level stabilization. |

### Structural vs. Thermal Physics Nuances
- **Thermal Conduction (Scalar Elliptic/Parabolic):** 1 DOF/node, scalar symmetric positive-definite (SPD) Laplacian. Trivially memory-bandwidth bound; matrix-free GMG converges in 5–10 PCG iterations even on complex geometries.
- **Linear Elasticity (Vector Elliptic):** 3 DOFs/node with cross-component coupling ($\lambda, \mu$). Near-incompressibility ($\nu \to 0.5$, e.g., elastomers/plasticity) causes shear/volumetric locking in Q1 voxels and degrades standard pointwise smoothers (requiring Q2/mixed formulations, B-bar/F-bar, or Vanka/patch smoothers).
- **Nonlinear / Finite-Strain Mechanics (Hyperelasticity, Plasticity):** Per-quadrature-point constitutive tangent tensors $\mathbb{C}(\mathbf{F})$ must be cached or recomputed inside Newton-Krylov iterations (`deal.II` and `libCEED` excel here via quadrature-point data caching).

---

## 2. Open-Source Library Survey

### 2.1 General-Purpose High-Order / Octree Matrix-Free Frameworks

#### **deal.II**
- **Repository:** [github.com/dealii/dealii](https://github.com/dealii/dealii)
- **Language / Backends:** C++20; MPI, OpenMP/TBB, SIMD (AVX2/AVX-512), GPU via Kokkos/CUDA (actively expanding)
- **License:** LGPL-2.1+ **or** Apache-2.0 with LLVM Exception *(note: parallel octree support via `p4est` pulls in GPL-2.0 unless using native `fullydistributed` or non-`p4est` backends)*
- **Domains Covered:** Structural mechanics (linear elasticity, finite-strain hyperelasticity, plasticity), thermal conduction, thermo-mechanics, fluid dynamics, electromagnetics, coupled multiphysics.
- **Architecture:** Industry-leading CPU matrix-free engine (`MatrixFree`, `FEEvaluation`) using sum-factorization across batched SIMD lanes, paired with both local-smoothing and global-coarsening GMG on 2:1 balanced adaptive octrees, plus native `NonMatching` CutFEM support.
- **Strengths:**
  - Gold-standard algorithmic maturity: supports $h$-, $p$-, and $hp$-multigrid, mixed-precision GMG, tensor-product hexahedra, and matrix-free CutFEM.
  - Outstanding documentation and step-by-step tutorials (including matrix-free GMG elasticity and heat transfer).
  - Proven scaling to billions of DOFs on supercomputers; strong `preCICE` adapter ecosystem (`matrix-free-dealii-precice`).
- **Weaknesses:**
  - Steep C++ template complexity and heavy build/dependency graph.
  - GPU support for the full matrix-free GMG + octree + CutFEM pipeline still trails its CPU SIMD backend in maturity and feature parity.
  - Distributed adaptive octree meshing relies heavily on `p4est` (GPLv2 licensing friction for permissive/commercial stacks).

#### **MFEM (+ libCEED)**
- **Repository:** [github.com/mfem/mfem](https://github.com/mfem/mfem) | [github.com/CEED/libCEED](https://github.com/CEED/libCEED)
- **Language / Backends:** C++ (MFEM) + C99 (libCEED); MPI, CUDA, HIP, SYCL, RAJA, OCCA, OpenMP
- **License:** BSD-3-Clause (MFEM), BSD-2-Clause (libCEED)
- **Domains Covered:** Structural mechanics (linear & finite-strain elasticity, elastodynamics), thermal diffusion, electromagnetics, compressible/incompressible fluids, topology optimization.
- **Architecture:** **Partial Assembly (PA)** and full matrix-free operators via `libCEED` QFunctions; supports uniform hex meshes, non-conforming octree AMR (native `NCMesh` or `p4est`), and $h$/$p$-multigrid preconditioners (including LOR — Low-Order Refined preconditioning via `hypre`).
- **Strengths:**
  - Fully permissive BSD licenses suitable for commercial/MIT integration.
  - First-class multi-vendor GPU performance portability (NVIDIA CUDA, AMD HIP, Intel SYCL) designed under the DOE Exascale Computing Project (CEED).
  - Clean separation between geometry/mesh (`MFEM`), matrix-free operator kernels (`libCEED`), and coarse-grid algebraic solvers (`hypre`).
- **Weaknesses:**
  - Less out-of-the-box support for voxel-native CutFEM/FCM than `deal.II` or `MLHP` (unfitted support relies mainly on Shifted Boundary Method research extensions).
  - Geometric multigrid on dynamically changing adaptive octrees requires more user wiring than `deal.II` or `AMReX`.

#### **AMReX (MLMG)**
- **Repository:** [github.com/AMReX-Codes/amrex](https://github.com/AMReX-Codes/amrex)
- **Language / Backends:** C++17; MPI, OpenMP, CUDA, HIP, SYCL (unified performance-portable `ParallelFor`)
- **License:** BSD-3-Clause
- **Domains Covered:** Thermal conduction/diffusion, conjugate heat transfer, incompressible/compressible CFD, electromagnetics, porous media, multi-phase flows; limited native structural elasticity (mostly FVM/FD operators).
- **Architecture:** Block-structured Cartesian AMR (`MultiFab` patches) with a built-in, GPU-native **Multi-Level Multi-Grid (MLMG)** matrix-free linear solver supporting cell-centered and nodal operators, plus native **Embedded Boundary (EB)** cut-cell geometry generated directly from implicit SDFs/CSG/STL.
- **Strengths:**
  - Arguably the strongest **permissively licensed GPU-native GMG + Cut-Cell (SDF)** framework available today.
  - Block-structured patches avoid per-voxel pointer chasing and saturate GPU memory bandwidth cleanly.
  - Seamless fallback to `hypre` or `PETSc` for bottom/coarse-grid solves.
- **Weaknesses:**
  - Primarily designed for Finite Volume / Finite Difference PDEs (scalar/vector advection-diffusion, Poisson, Helmholtz); lacks built-in high-order FEM solid mechanics (e.g., hyperelasticity, stress recovery, Q2 structural elements), which must be implemented as custom nodal `MLLinOp` operators.
  - Block-structured patch AMR is coarser in granularity than leaf-level octrees or VDB sparse grids for thin CAD shells.

#### **hypre (Struct / SStruct / PFMG / SMG)**
- **Repository:** [github.com/hypre-space/hypre](https://github.com/hypre-space/hypre)
- **Language / Backends:** C/C++; MPI, OpenMP, CUDA, HIP, SYCL
- **License:** Dual Apache-2.0 / MIT
- **Domains Covered:** General elliptic/parabolic PDEs on structured and semi-structured grids (thermal diffusion, Poisson, elasticity via block stencils).
- **Architecture:** `PFMG` (Parallel Semicoarsening Geometric Multigrid) and `SMG` operate on structured Cartesian boxes (`Struct`) and composite AMR grids (`SStruct`), alongside `BoomerAMG` for algebraic coarse solves.
- **Strengths:**
  - Battle-tested HPC solver library with dual MIT/Apache-2.0 licensing and mature GPU support.
  - `PFMG` handles strong grid/material anisotropy automatically via semi-coarsening.
  - Ideal as a **coarse-grid AMG solver** (`BoomerAMG`) underneath a custom matrix-free GMG fine-grid hierarchy.
- **Weaknesses:**
  - `Struct` interface still stores explicit stencil coefficients per cell (stencil-based rather than strictly matrix-free on-the-fly computation), increasing VRAM footprint for 3D vector elasticity (27-point $3 \times 3$ stencils).
  - Not a standalone discretization or geometry library; requires an external driver.

#### **Dendro (`Dendro-5.01` / `Dendro-GR`)**
- **Repository:** [github.com/paralab/Dendro-5.01](https://github.com/paralab/Dendro-5.01)
- **Language / Backends:** C++; MPI, OpenMP, GPU (CUDA) in newer branches
- **License:** MIT (modern 5.x releases; legacy 4.x was GPL)
- **Domains Covered:** Astrophysics (numerical relativity), scalar elliptic PDEs, linear elasticity, fluid-structure research, general octree PDEs.
- **Architecture:** Distributed-memory 2:1 balanced adaptive octrees partitioned via Hilbert/Morton space-filling curves, featuring matrix-free FEM traversal and an octree geometric multigrid (`omg`) module.
- **Strengths:**
  - True end-to-end MIT-licensed distributed octree + matrix-free FEM + GMG architecture without `p4est` GPL constraints.
  - Demonstrated extreme scalability (hundreds of thousands of cores) for dynamic octree coarsening/refinement.
- **Weaknesses:**
  - Academic research codebase with sparse documentation and smaller community compared to `deal.II`, `MFEM`, or `AMReX`.
  - Lacks turnkey engineering physics modules (thermal/structural BC tooling, CAD/SDF cut-cell integration).

---

### 2.2 Voxel-Specialized Structural & Topology Optimization GMG Solvers

These repositories implement the classic **Wu–Dick–Westermann / Liu–Hu–Sifakis** high-resolution voxel elasticity GMG architecture (matrix-free Hex8 stencils, mixed-precision GPU/SIMD execution, Galerkin coarsening). They are invaluable **architectural blueprints** and benchmarks even when narrower in physics scope.

#### **`spgrid_topo_opt` (Narrow-Band Topology Optimization on SPGrid)**
- **Repository:** [github.com/yuanming-hu/spgrid_topo_opt](https://github.com/yuanming-hu/spgrid_topo_opt)
- **Language / Backends:** C++14; CPU multi-threading + AVX2 / AVX-512 SIMD (no GPU backend)
- **License:** MIT
- **Domains Covered:** Large-scale 3D linear elasticity and structural topology optimization (up to >1 billion voxels on a single workstation).
- **Architecture:** Uses **SPGrid** (virtual-memory-backed sparse paged Cartesian grid) with a 6-level matrix-free geometric multigrid solver, mixed-precision (`fp32` V-cycle / `fp64` residual), and AVX-512 vectorized Hex8 stencil kernels.
- **Strengths:**
  - Landmark reference implementation proving billion-voxel structural analysis is feasible on a single machine using sparse pages + matrix-free GMG.
  - Clean demonstration of narrow-band active-voxel sparsity avoiding void memory overhead.
- **Weaknesses:**
  - CPU-only (x86 AVX-512 tuned; relies on Linux `mmap`/virtual-memory paging tricks).
  - Staircased voxel boundaries (no cut-cell/FCM); linear isotropic elasticity only.

#### **`TOP3D_XL` & `GMGS-3D` (Wang et al., TUM)**
- **Repositories:** [github.com/PSLer/TOP3D_XL](https://github.com/PSLer/TOP3D_XL) | `Junpeng-Wang-TUM/GMGS-3D` (MATLAB File Exchange / GitHub)
- **Language / Backends:** MATLAB (vectorized / MEX C++)
- **License:** Open-source academic (BSD/MIT-style research code)
- **Domains Covered:** 3D static linear structural FEA (displacement & stress recovery) and compliance topology optimization on Cartesian voxel grids (up to ~128M elements).
- **Architecture:** Element-index-based matrix-free Hex8 stencil operator paired with geometric multigrid V-cycles (non-dyadic Galerkin coarsening in `TOP3D_XL`, damped Jacobi smoother) preconditioning Conjugate Gradient.
- **Strengths:**
  - Exceptionally readable reference algorithms for matrix-free voxel GMG and non-dyadic Galerkin coarsening.
  - Handles arbitrary non-power-of-two voxel bounding boxes cleanly.
- **Weaknesses:**
  - MATLAB implementation is unsuitable for production deployment or GPU execution.
  - Uniform voxel discretization (staircased boundaries, isotropic linear elasticity only).

#### **`PyTopo3D`, `TOF3D`, and `TopOpt-in-OpenMP-Multi-GPU`**
- **Repositories:**
  - [github.com/jihoonkim888/PyTopo3D](https://github.com/jihoonkim888/PyTopo3D) (Python + CuPy fused CUDA kernels)
  - `TOF3D` (Python + Taichi single-GPU `fp32` matrix-free MGCG)
  - [github.com/topopt/TopOpt-in-OpenMP-Multi-GPU](https://github.com/topopt/TopOpt-in-OpenMP-Multi-GPU) (C++ OpenMP GPU target offloading)
- **License:** Permissive open-source (MIT / BSD variants; verify per repo)
- **Domains Covered:** 3D linear elastic compliance & structural topology optimization on uniform Cartesian voxel grids.
- **Architecture:** GPU-resident matrix-free Hex8 stencil operators with Chebyshev/Jacobi or colored Gauss-Seidel smoothers and geometric multigrid V-cycles inside PCG.
- **Strengths:**
  - Demonstrate near-peak GPU memory bandwidth utilization for 3D elasticity on uniform voxel grids (tens of millions of voxels on a single RTX 4090 / A100).
  - Compact, hackable GPU kernel templates directly reusable for custom structural/thermal GMG engines.
- **Weaknesses:**
  - Narrow domain scope (linear elasticity compliance only; no thermal coupling, no nonlinear materials, no octree AMR, no cut-cells).
  - Single-precision GPU variants (`TOF3D`) can lose accuracy on slender/high-aspect-ratio engineering parts without mixed-precision defect correction.

#### **`VoxelFEM` (`MeshFEM/VoxelFEM`)**
- **Repository:** [github.com/MeshFEM/VoxelFEM](https://github.com/MeshFEM/VoxelFEM)
- **Language / Backends:** C++ with Python bindings; CPU multi-threaded (OpenMP/TBB) + SuiteSparse
- **License:** Open-source academic (GPL/MIT mixed depending on SuiteSparse linkage)
- **Domains Covered:** Linear elasticity, homogenization, microstructure/metamaterial design, topology optimization on regular voxel grids.
- **Architecture:** Structured voxel FEM engine with multigrid-preconditioned CG and direct coarse solvers.
- **Strengths:**
  - Clean C++/Python API with strong support for periodic boundary conditions and material homogenization.
- **Weaknesses:**
  - CPU-bound, uniform grids only, limited active maintenance compared to major HPC libraries.

---

### 2.3 Programmable GPU Spatial DSLs & Emerging Solvers

#### **NVIDIA Warp (`warp.fem`)**
- **Repository:** [github.com/NVIDIA/warp](https://github.com/NVIDIA/warp)
- **Language / Backends:** Python JIT compiled to CUDA C++ / CPU C++
- **License:** Apache-2.0
- **Domains Covered:** Solid mechanics (linear/hyperelastic FEM, MPM), thermal diffusion, fluids, rigid/deformable contact, differentiable physics.
- **Architecture:** Embedded FEM DSL (`warp.fem`) supporting dense grids and GPU-native sparse **`fem.Nanogrid`** / **`fem.AdaptiveNanogrid`** backed by **NanoVDB**, with automatic differentiation, BSR sparse assembly, and custom GPU kernels for matrix-free Krylov/GMG solvers.
- **Strengths:**
  - Uniquely bridges **NanoVDB sparse voxel hierarchies** and **GPU FEM** in an Apache-2.0 Python framework.
  - Native autodiff enables inverse design, sensitivity analysis, and topology/shape optimization.
  - Integrates seamlessly with **XLB** (LBM fluid solver) on the same GPU memory space.
- **Weaknesses:**
  - Does not ship a turnkey, production-hardened octree CutFEM + algebraic/geometric multigrid solver out of the box—you must write the GMG hierarchy and cut-cell quadrature kernels yourself.
  - Primarily optimized for NVIDIA CUDA GPUs (limited non-NVIDIA GPU portability).

#### **Taichi**
- **Repository:** [github.com/taichi-dev/taichi](https://github.com/taichi-dev/taichi)
- **Language / Backends:** Python DSL compiled to CUDA, Vulkan, Metal, OpenGL, CPU (LLVM)
- **License:** Apache-2.0
- **Domains Covered:** MPM, voxel FEM, multigrid Poisson/elasticity, LBM, topology optimization, differentiable simulation.
- **Architecture:** Decouples compute kernels from hierarchical sparse data structures (`SNode`: dense, pointer, bitmasked, dynamic trees), making matrix-free sparse-grid GMG straightforward to express in ~300 lines of Python.
- **Strengths:**
  - Cross-platform GPU support (including **Apple Silicon Metal** and Vulkan, unlike CUDA-only stacks).
  - Proven track record for GPU sparse-grid matrix-free GMG (e.g., `TOF3D`, `taichi_LBM3D`, MPM-FEM).
- **Weaknesses:**
  - Not an engineering FEA library—no built-in CAD ingestion, cut-cell quadrature, high-order FE basis library, or distributed multi-node MPI scaling.
  - Upstream maintenance cadence has slowed relative to NVIDIA Warp.

#### **MuSpectre (`muGrid` / `muFFT` / `muTopOpt`)** *(Adjacent Spectral Paradigm)*
- **Repository:** [github.com/muSpectre/muSpectre](https://github.com/muSpectre/muSpectre)
- **Language / Backends:** C++ / Python; MPI, OpenMP, FFTW/PFFT/cuFFT
- **License:** LGPL-3.0
- **Domains Covered:** Periodic voxel homogenization of nonlinear heterogeneous solids (elasto-plasticity, finite strain, thermal conductivity, composite micromechanics).
- **Architecture:** Matrix-free **FFT-based Lippmann-Schwinger** and spectral-preconditioned CG/Newton solvers on uniform voxel RVEs (also includes `muTopOpt` with multigrid preconditioning).
- **Strengths:**
  - Blazingly fast $O(N \log N)$ matrix-free solver for periodic Representative Volume Elements (RVEs) and voxelized CT-scan microstructures with arbitrary nonlinear constitutive laws.
- **Weaknesses:**
  - Inherently restricted to **periodic boundary conditions** on uniform Cartesian grids; unsuitable for general arbitrary-BC engineering parts without awkward buffer-zone padding.

#### **`frankensim`** *(Emerging Rust Kernel)*
- **Repository:** [github.com/Dicklesworthstone/frankensim](https://github.com/Dicklesworthstone/frankensim)
- **Language / Backends:** Rust
- **License:** Open-source (check repo for current terms)
- **Domains Covered:** Experimental structured/voxel-adjacent solid mechanics and steady thermal conduction.
- **Architecture:** Rust simulation kernel featuring matrix-free operators, mixed-precision iterative refinement, and $p$-multigrid solvers.
- **Strengths:**
  - Modern memory-safe Rust design exploring matrix-free mixed-precision engineering kernels.
- **Weaknesses:**
  - Early-stage/experimental; not yet battle-tested for large-scale industrial 3D multiphysics.

---

## 3. Comparative Summary Table

| Library | Language | Uniform / Octree | GPU Support | Structural | Thermal | Cut-Cell / SDF | License | Maturity |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **deal.II** | C++ | Octree (`p4est`) | Partial (Kokkos) | High (NL) | High | Yes (`NonMatching`) | Apache-2.0 / LGPL *(p4est GPLv2)* | Production HPC |
| **MFEM + libCEED** | C++ / C | Both (`NCMesh`) | Full (CUDA/HIP/SYCL) | High (NL) | High | Limited (SBM) | BSD-3 / BSD-2 | Production HPC |
| **AMReX (MLMG)** | C++ | Block AMR | Full (CUDA/HIP/SYCL) | Low (custom) | High | Native EB (SDF) | BSD-3 | Production HPC |
| **hypre (PFMG)** | C / C++ | Structured/AMR | Full (CUDA/HIP/SYCL) | Medium | High | No | Apache-2.0 / MIT | Production HPC |
| **Dendro-5** | C++ | Octree (SFC) | Partial (CUDA) | Medium | Medium | No | MIT | Research HPC |
| **spgrid_topo_opt** | C++ | Sparse Paged | No (AVX-512 CPU) | Linear only | No | No | MIT | Research Ref |
| **TOP3D_XL / GMGS-3D** | MATLAB | Uniform | No | Linear only | No | No | Academic | Research Ref |
| **PyTopo3D / TOF3D** | Python/CUDA | Uniform | Full (CUDA/Taichi) | Linear only | No | No | Permissive | Research Ref |
| **NVIDIA Warp** | Python/CUDA | Uniform & NanoVDB | Full (CUDA) | Medium (DSL) | Medium (DSL) | Custom | Apache-2.0 | Production DSL |
| **Taichi** | Python | Sparse `SNode` | CUDA/Vulkan/Metal | Custom DSL | Custom DSL | Custom | Apache-2.0 | Mature DSL |
| **MuSpectre** | C++ / Python | Uniform (Periodic) | Partial (cuFFT) | Nonlinear RVE | RVE | No | LGPL-3.0 | Production RVE |
