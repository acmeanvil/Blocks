# 04 — Cut-Cell, Immersed Boundary, and Finite Cell Method (FCM)

## 1. Why Unfitted / Cut-Cell Methods Are Essential for Voxel Engineering

Naive voxelization ("lego" / staircased meshes) fails for serious structural and fluid engineering analysis:
- **Structural Mechanics:** Staircased boundaries create artificial $90^\circ$ re-entrant corners at every surface voxel, producing **non-convergent stress concentrations** (von Mises stress errors of 30–100%+ that *do not vanish* under uniform refinement!).
- **Thermal / Conjugate Heat Transfer:** Staircased surfaces overestimate true surface area by a geometric factor up to $\sim\sqrt{3}$ ($\approx 1.5\times$ on average in 3D), corrupting convective heat transfer rates ($h A \Delta T$) unless area corrections are applied.
- **Fluid Dynamics (LBM):** Simple bounce-back yields only first-order $O(h)$ wall accuracy and distorts aerodynamic drag, wall shear stress, and narrow-channel pressure drops.

**Unfitted / Immersed methods** preserve the speed and meshing-free simplicity of a Cartesian/octree voxel grid while recovering smooth geometric accuracy from an implicit **SDF** or surface mesh.

---

## 2. Taxonomy of Unfitted Methods & Their GMG Interaction

| Method | Physics Domain | How Cut Geometry Is Handled | Small-Cut Stability Fix | Matrix-Free GMG Compatibility |
| :--- | :--- | :--- | :--- | :--- |
| **Finite Cell Method (FCM)** | Structural & Thermal (high-order $p$-FEM / IGA) | Extend domain into fictitious void with tiny stiffness $\alpha \approx 10^{-6}$–$10^{-9}$; integrate cut cells via **adaptive octree sub-cell quadrature** or moment-fitting. | Fictitious $\alpha$-stiffness + optional eigenvalue/preconditioner stabilization; weak BCs via **Nitsche's method** or penalty. | **Challenging:** Small $\alpha$ + tiny cut fractions severely degrade pointwise Jacobi smoothers; requires **block/Schwarz smoothers**, $p$-multigrid, or localized direct solves on cut cells. |
| **CutFEM** | Structural, Thermal, Fluid, Multiphysics | Integrate strictly over physical subdomain $\Omega \cap T$ (no fictitious void); interface integrals via level-set/SDF triangulation or moment-fitting. | **Ghost Penalty stabilization** on faces shared by cut cells (bounds condition number independent of cut position!). | **Good (and actively advancing):** Ghost-penalty-stabilized CutFEM preserves uniform conditioning, enabling **matrix-free GMG** (recently demonstrated in `deal.II`!). |
| **Aggregated FEM (AgFEM)** | Structural & Thermal | Identify "bad" cut cells with tiny volume fraction and **algebraically aggregate** their DOFs into neighboring well-posed interior cells. | Elimination of ill-conditioned DOFs by construction (no penalty tuning parameters needed!). | **Very Good:** Produces well-conditioned SPD systems directly amenable to standard Krylov + AMG/GMG solvers (`GridapEmbedded`). |
| **Shifted Boundary Method (SBM)** | Structural, Thermal, CFD | **Never cuts cells at all!** Surrogate boundary snaps to voxel faces; boundary conditions are shifted from the true SDF surface to the surrogate boundary via a **Taylor series expansion**. | No small-cut cells exist! Optimal high-order conditioning by construction. | **Excellent:** Standard uncut voxel stencils everywhere; trivially compatible with GPU matrix-free GMG (main catch: non-symmetric boundary terms for high-order Taylor shifts, and requires accurate $\nabla \phi$ distance vectors). |
| **Cut-Cell Finite Volume (EB / Embedded Boundary)** | Thermal Diffusion, CFD, CHT | Computes exact cut-cell **volume fractions**, **face apertures**, **centroids**, and **boundary normals** directly from SDFs; modifies FV flux stencils on cut cells. | **Flux redistribution** (explicit time-stepping) or implicit volume-weighted EB operators (`MLEBABecLap`). | **Excellent (for FVM):** Proven GPU matrix-free MLMG in `AMReX` EB. Less suited to high-order solid elasticity. |
| **Immersed Boundary Method (IBM)** | Fluid-Structure Interaction (LBM / Navier-Stokes) | Lagrangian surface markers exchange forces/velocities with the Eulerian fluid voxel grid via regularized Dirac delta kernels. | Multi-direct forcing iterations enforce strict no-slip; naturally handles moving/deforming bodies. | **N/A for LBM** (explicit local forcing); for implicit Navier-Stokes IBM, standard Cartesian Poisson GMG remains completely uncut! |

### The Core Bottleneck: Cut-Cell Quadrature & Conditioning
1. **Quadrature Cost:** In 3D FCM, naive octree sub-division of a cut voxel to depth $d=4$ generates hundreds of sub-cells ($\sim 10^3$ quadrature points per cut cell), breaking uniform SIMD/GPU thread balance. **Moment-fitting quadrature**, **Smart Octrees** (combining sub-cells with marching-cubes/trimmed-tetrahedral surfaces), or **Shifted Boundary Method** drastically reduce per-cut-cell work and are critical for GPU performance.
2. **Dirichlet BC Enforcement:** Because boundaries do not align with grid nodes, essential (Dirichlet) BCs (fixed displacements, prescribed temperatures) must be enforced weakly via **Nitsche's method** (consistent, symmetric, optimal convergence, requires stabilization parameter $\gamma$) or the **Penalty method** (simpler, but ill-conditioned for large penalties).

---

## 3. Open-Source Library Survey

### 3.1 Unfitted FEM / CutFEM / Finite Cell Method Libraries

#### **deal.II (`NonMatching` / CutFEM Module)**
- **Repository:** [github.com/dealii/dealii](https://github.com/dealii/dealii) (Tutorials `step-85`, `step-87`, and recent matrix-free CutFEM extensions)
- **Language / Backends:** C++20; MPI, SIMD (CPU), Kokkos (evolving GPU)
- **License:** Apache-2.0 with LLVM Exception / LGPL-2.1+ *(p4est octree is GPL-2.0)*
- **Domains Covered:** Thermal diffusion, Poisson/Stokes, linear & nonlinear solid mechanics, moving-interface multiphysics.
- **Architecture:** `NonMatching::MeshClassifier` classifies octree/Cartesian cells into inside/outside/intersected using a discrete level-set/SDF field; `NonMatching::QuadratureGenerator` (Algoim / Saye high-order implicit quadrature!) generates accurate volume and surface quadrature rules on cut cells; supports Ghost Penalty stabilization and **matrix-free operator evaluation**.
- **Strengths:**
  - Integrates **Saye's high-order implicit level-set quadrature** (far fewer quadrature points than octree subdivision!), Ghost Penalty stabilization, adaptive octrees, and matrix-free execution in one library.
  - Best open-source proof point that **matrix-free GMG + CutFEM** works at scale.
- **Weaknesses:**
  - Complex C++ API; matrix-free CutFEM with GPU GMG is still bleeding-edge research rather than turnkey.

#### **MLHP (Multi-Level $hp$-FEM & Finite Cell Method)**
- **Repository:** [gitlab.com/hpfem/code/mlhp](https://gitlab.com/hpfem/code/mlhp) (PyPI: `mlhp`)
- **Language / Backends:** C++20 with Python bindings; CPU multi-threaded (OpenMP)
- **License:** **MIT**
- **Domains Covered:** Structural mechanics (linear elasticity, thermo-elasticity), thermal conduction, wave propagation, additive manufacturing process simulation (laser powder-bed fusion).
- **Architecture:** Data-oriented C++ successor to FCMLab specifically engineered for **Finite Cell Method (FCM)** + **multi-level $hp$-refinement** directly on implicit SDFs, STLs, and voxel/CT-scan data.
- **Strengths:**
  - **MIT license** with clean, modern C++/Python design specifically targeting FCM on voxel/implicit geometries.
  - Sophisticated space-tree / moment-fitting cut-cell quadrature and $hp$-refinement around sharp re-entrant corners and thin features.
- **Weaknesses:**
  - Primarily assembled sparse-matrix CPU solvers (no GPU-native matrix-free GMG backend out of the box).
  - Smaller user community than `deal.II` or `MFEM`.

#### **Nutils**
- **Repository:** [github.com/evalf/nutils](https://github.com/evalf/nutils)
- **Language / Backends:** Python (NumPy/SciPy vectorized C kernels)
- **License:** **MIT**
- **Domains Covered:** Structural mechanics, Isogeometric Analysis (IGA / B-splines), Finite Cell Method (FCM), fracture/phase-field, fluid mechanics, multiphysics.
- **Architecture:** Expressive mathematical Python FEM/IGA engine with native trimmed/immersed topologies, octree-based sub-cell integration for FCM, and hierarchical spline refinement.
- **Strengths:**
  - Very clean, concise mathematical syntax for prototyping **FCM + B-spline IGA** on implicit SDF geometries.
  - Permissive **MIT license** and strong academic pedigree in immersed IGA/FCM.
- **Weaknesses:**
  - CPU Python execution with assembled sparse matrices; not engineered for billion-DOF GPU matrix-free GMG workloads.

#### **ngsxfem (NGSolve Unfitted FEM Add-on)**
- **Repository:** [github.com/ngsxfem/ngsxfem](https://github.com/ngsxfem/ngsxfem)
- **Language / Backends:** C++ with Python frontend (built on Netgen/NGSolve); CPU multi-threaded / MPI
- **License:** LGPL-2.1 (follows NGSolve ecosystem terms)
- **Domains Covered:** CutFEM, XFEM, TraceFEM (surface PDEs), Finite Cell Method, two-phase fluids, fluid-structure interaction, thermal/structural unfitted PDEs.
- **Architecture:** Extends NGSolve with high-order level-set geometry approximations (`lsetp1` + isoparametric mesh deformation for high-order curved cut interfaces), cut-cell quadrature, and facet-based Ghost Penalty stabilization.
- **Strengths:**
  - Arguably the most flexible, feature-complete research toolkit for **high-order CutFEM / TraceFEM / Space-Time unfitted FEM**.
  - High-order isoparametric cut-surface recovery avoids massive octree quadrature refinement.
- **Weaknesses:**
  - Focused primarily on unstructured/simplex background meshes (though hex grids are supported) and assembled sparse solvers rather than GPU matrix-free voxel GMG.

#### **GridapEmbedded (`Gridap.jl` Ecosystem)**
- **Repository:** [github.com/gridap/GridapEmbedded.jl](https://github.com/gridap/GridapEmbedded.jl)
- **Language / Backends:** Julia; CPU (MPI via `GridapDistributed`)
- **License:** **MIT**
- **Domains Covered:** Linear/nonlinear elasticity, thermal diffusion, Stokes/Navier-Stokes, topology optimization on Cartesian & octree grids (`GridapP4est`).
- **Architecture:** Implements **CutFEM**, **Finite Cell Method**, and **Aggregated FEM (AgFEM)** directly over implicit analytical CSG/SDF trees and STL meshes, with clean composable weak forms.
- **Strengths:**
  - Reference open-source implementation of **AgFEM** (Aggregated FEM), which completely eliminates small-cut ill-conditioning without tuning Ghost Penalty parameters—making multigrid preconditioning dramatically more reliable!
  - Clean Julia abstractions and MIT license.
- **Weaknesses:**
  - Julia ecosystem (harder to embed directly in C++/Rust engines) and limited GPU matrix-free GMG maturity compared to C++/CUDA frameworks.

#### **Fieldcraft (`fieldcraft-fcm`)** *(Emerging Rust)*
- **Repository:** [github.com/tangency-labs/fieldcraft](https://github.com/tangency-labs/fieldcraft)
- **Language / Backends:** Rust
- **License:** Open-source (check repo for current terms)
- **Domains Covered:** Linear static structural analysis, thermal, and fluid experiments directly on Cartesian grids without volume meshing.
- **Strengths:** Pure Rust implementation of a **Finite Cell Method** module (`fieldcraft-fcm`), useful architectural reference if building a Rust-native voxel solver.
- **Weaknesses:** Early-stage project; lacks mature GPU acceleration, octree AMR, and large-scale engineering validation.

---

### 3.2 Cut-Cell Finite Volume & Immersed Boundary Libraries

#### **AMReX Embedded Boundary (EB)**
- **Repository:** [github.com/AMReX-Codes/amrex](https://github.com/AMReX-Codes/amrex)
- **Language / Backends:** C++17; MPI, OpenMP, CUDA, HIP, SYCL
- **License:** **BSD-3-Clause**
- **Domains Covered:** Thermal conduction/diffusion, conjugate heat transfer, compressible & incompressible CFD, multiphase/particulate flows in complex CAD/SDF domains.
- **Architecture:** Evaluates implicit SDF/CSG/STL geometry on block-structured AMR grids to generate exact cut-cell volume fractions, centroids, and face apertures; feeds directly into GPU-native **MLMG** geometric multigrid operators (`MLEBABecLap`).
- **Strengths:**
  - Production-proven, **BSD-3 GPU-native Cut-Cell + GMG** stack (used in DOE codes like `MFIX-Exa`, `PeleC`, `PeleLMeX`, `incflo`).
  - Handles arbitrary complex internal cooling channels and irregular CAD shapes natively on GPUs.
- **Weaknesses:**
  - Finite-volume / finite-difference paradigm; does not natively provide FEM structural elasticity or high-order FCM.

#### **IBAMR (Immersed Boundary Adaptive Mesh Refinement)**
- **Repository:** [github.com/IBAMR/IBAMR](https://github.com/IBAMR/IBAMR)
- **Language / Backends:** C++ / Fortran; MPI (built on SAMRAI, PETSc, hypre, libMesh)
- **License:** **BSD-3-Clause**
- **Domains Covered:** Fluid-Structure Interaction (FSI) with large deformations (cardiovascular/valves, soft robotics, flexible structures in incompressible flow).
- **Architecture:** Eulerian Cartesian AMR fluid solver (SAMRAI + hypre/PETSc GMG/AMG) coupled to Lagrangian structural meshes (libMesh FEM or immersed springs) via smoothed Dirac delta IB kernels.
- **Strengths:**
  - Gold standard for **large-deformation FSI** on adaptive Cartesian grids under a permissive BSD-3 license.
- **Weaknesses:**
  - Heavy legacy dependency stack (SAMRAI + PETSc + hypre + libMesh); primarily CPU/MPI rather than GPU-native; uses Navier-Stokes FVM rather than LBM.

#### **MFEM (Shifted Boundary Method Research Extensions)**
- **Repository:** [github.com/mfem/mfem](https://github.com/mfem/mfem) (and SBM research integrations)
- **Notes:** While `MFEM` does not ship a full CutFEM quadrature engine like `deal.II` or `MLHP`, its high-order partial-assembly/GPU architecture pairs naturally with the **Shifted Boundary Method (SBM)**—avoiding cut-cell quadrature entirely while retaining matrix-free GPU throughput. Worth monitoring as an alternative to FCM/CutFEM for GPU-first structural/thermal voxel solvers.

---

## 4. Comparative Summary Table

| Library | Method(s) | Geometry Input | Stabilization | Matrix-Free GMG | GPU Support | License |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **deal.II (`NonMatching`)** | CutFEM, FCM | Level-set / SDF | Ghost Penalty, Nitsche | **Yes (evolving)** | Partial (Kokkos) | Apache-2.0 / LGPL |
| **MLHP** | **FCM** + multi-level $hp$ | SDF, STL, Voxel | $\alpha$-fictitious, Nitsche | No (assembled) | No (CPU) | **MIT** |
| **Nutils** | **FCM**, CutFEM, IGA | Implicit / SDF | $\alpha$-fictitious, Nitsche | No (assembled) | No (CPU) | **MIT** |
| **ngsxfem** | CutFEM, XFEM, TraceFEM | High-order level-set | Ghost Penalty, Nitsche | Limited | No (CPU) | LGPL-2.1 |
| **GridapEmbedded** | **AgFEM**, CutFEM, FCM | CSG/SDF, STL | **Cell Aggregation** | Possible (AMG/GMG) | No (CPU) | **MIT** |
| **AMReX EB** | **Cut-Cell FVM** | Implicit SDF, CSG, STL | Volume-weighted EB / Redistribution | **Yes (MLMG)** | **Full (All GPUs)** | **BSD-3-Clause** |
| **IBAMR** | Immersed Boundary (FSI) | Lagrangian FEM + AMR | IB Delta Kernels | Yes (hypre/PETSc) | Limited (CPU/MPI) | **BSD-3-Clause** |
| **Fieldcraft** | FCM | Cartesian / SDF | Fictitious domain | Experimental | No (CPU) | Open-Source (Rust) |
