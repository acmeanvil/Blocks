# 05 — Reference Architecture, Multiphysics Coupling & License Strategy

## 1. Unified Voxel Engineering Architecture

Combining **SDF/SVO geometry**, **Cut-Cell / FCM**, **Matrix-Free GMG (structural/thermal)**, and **LBM (fluids)** yields a single meshing-free engineering pipeline where CAD/implicit models go directly to multiphysics simulation—eliminating the #1 bottleneck in industrial CAE (watertight B-rep defeaturing and tetrahedral meshing).

```mermaid
flowchart TD
    G["Implicit Geometry / CAD\n(SDF Expression DAG, OpenVDB/NanoVDB, or STL)"] --> C["Cell Classifier & Geometry Preprocessor\n(Inside / Outside / Cut + SDF Distance & Normals)"]

    C --> GRID["Shared Hierarchical Grid Backbone\n(Block-Sparse Bricks / 2:1 Balanced Octree / AMReX Patches)"]

    GRID --> SOLID["Solid Domain (Structural & Thermal)\nCut-Cell / FCM / AgFEM / SBM\n+ Matrix-Free GMG (Mixed-Precision PCG)"]
    GRID --> FLUID["Fluid Domain (CFD & Thermal)\nLBM (D3Q19/D3Q27 Cumulant/TRT/KBC)\n+ Curved Wall (Bouzidi SDF q) / IBM"]

    SOLID <-->|"Interface Coupling (CHT / FSI)\nHeat Flux & Temp | Pressure & Displacement\n(Shared-Voxel Direct or preCICE)"| FLUID

    SOLID --> POST["In-Situ Post-Processing & Optimization\n(Stress/Temp on SDF Isosurface, Adjoint/TopOpt)"]
    FLUID --> POST
```

### Critical Integration Patterns Between the Four Pillars

1. **Geometry $\to$ Both Solvers via Exact SDF:**
   - **To Structural/Thermal Cut-Cell / FCM:** Use interval arithmetic (`fidget`-style) or narrow-band `NanoVDB` to classify active cells into *interior*, *cut*, and *void*. Only cut cells incur quadrature/SBM/aggregation overhead; interior cells execute pure, branchless matrix-free Hex8/Q2 stencils at peak memory bandwidth.
   - **To LBM Fluid:** Use the exact same SDF to compute sub-voxel wall intersection fractions $q \in (0, 1]$ along each lattice link crossing $\phi = 0$ for second-order **Bouzidi / interpolated bounce-back**, and exact surface normals $\mathbf{n} = \nabla \phi$ for wall-shear stress and heat-flux recovery.
2. **Unified Memory Layout (Avoid Pointer-Chasing SVOs in Solver Loops):**
   - Store active domains in **fixed-size dense bricks** (e.g., $8^3$ or $16^3$ blocks like `NanoVDB` leaves or `AMReX` boxes) indexed by a coarse octree/hash map.
   - Every brick contains contiguous Structure-of-Arrays (SoA) fields, enabling coalesced GPU warps for **both** matrix-free GMG smoothers and LBM in-place streaming (`Esoteric Pull` / `AA-Pattern`).
3. **Making Cut-Cells Play Nicely with Matrix-Free GMG:**
   - Standard FCM ($\alpha = 10^{-8}$) breaks simple Jacobi GMG smoothers. Three proven remedies exist:
     1. **Cell Aggregation (AgFEM):** Algebraically constrain tiny cut-cell DOFs to interior neighbors—preserves SPD matrix conditioning so standard Chebyshev-Jacobi GMG converges smoothly.
     2. **Shifted Boundary Method (SBM):** Keep the matrix-free voxel operator completely uncut and shift boundary conditions onto the surrogate voxel boundary via Taylor expansion using the SDF distance vector $\mathbf{d} = -\phi \nabla \phi$.
     3. **CutFEM + Ghost Penalty:** Add face-based normal-derivative jumps on cut-cell faces (can be evaluated matrix-free via 1D face sum-factorization, as in `deal.II`).

---

## 2. Multiphysics Coupling: CHT & FSI Between GMG and LBM

When pairing a **Matrix-Free GMG solid/thermal solver** with an **LBM fluid solver**, there are two primary coupling architectures:

### Option A: Shared-Grid Direct GPU Coupling (Tightest & Fastest)
- **How it works:** Solid voxels ($\phi \le 0$) and fluid voxels ($\phi > 0$) reside on the **same GPU block-sparse grid** (or aligned octree levels).
- **Conjugate Heat Transfer (CHT):**
  - Fluid advances via LBM momentum + thermal LBM (or hybrid FV advection-diffusion); solid temperature advances via Matrix-Free GMG (implicit steady or Crank-Nicolson diffusion—avoiding explicit CFL restrictions when solid thermal diffusivity $\alpha_s \gg \alpha_f$).
  - At cut cells ($\phi = 0$), Dirichlet-Neumann / Robin continuity ($T_s = T_f$, $k_s \nabla T_s \cdot \mathbf{n} = k_f \nabla T_f \cdot \mathbf{n}$) is exchanged directly in GPU memory with zero host-device copies or surface remeshing.
- **Fluid-Structure Interaction (FSI):**
  - Fluid stress/pressure from LBM boundary links maps directly to traction loads on cut solid cells; resulting solid displacements $\mathbf{u}$ deform the SDF ($\tilde{\phi}(\mathbf{x}) = \phi(\mathbf{x} - \mathbf{u})$) or drive LBM **Immersed Boundary (IBM)** forcing markers.
- **Best Frameworks for Option A:** Custom C++/CUDA/WGPU engine, **NVIDIA Warp (`warp.fem` + `XLB`)**, or **Taichi** (`taichi` GMG + `taichi_LBM3D`).

### Option B: Partitioned Black-Box Coupling via **preCICE**
- **Repository:** [github.com/precice/precice](https://github.com/precice/precice) (**LGPL-3.0**)
- **How it works:** Run two independent, best-in-class solvers (e.g., `deal.II` or `MFEM` matrix-free GMG for solid/thermal + `OpenLB` or `waLBerla` for LBM fluid) as separate MPI executables exchanging interface data over TCP/MPI via preCICE.
- **Strengths:** Production-ready **IQN-ILS quasi-Newton implicit coupling** (essential for strong added-mass FSI stability), RBF/nearest-projection non-matching data mapping, sub-cycling (matching small explicit LBM timesteps to larger implicit structural/thermal steps), and existing adapters (`matrix-free-dealii-precice`, `waLBerla`, `OpenLB`).
- **Weaknesses:** Surface-mesh extraction/interpolation overhead; inter-process CPU/MPI data transfer breaks zero-copy single-GPU performance.

---

## 3. License Compatibility Matrix (Critical for an MIT Repo)

Because `Blocks` is **MIT-licensed**, license boundaries determine which libraries can be linked directly vs. called as isolated external processes vs. studied only as algorithmic references:

| License Tier | Compatibility with MIT / Commercial Use | Libraries in Survey |
| :--- | :--- | :--- |
| **Permissive (MIT / BSD / Apache-2.0)** | **Direct integration** (static or dynamic linking, commercial-friendly) | `MFEM` (BSD-3), `libCEED` (BSD-2), `AMReX` (BSD-3), `hypre` (MIT/Apache-2.0), `MLHP` (MIT), `Nutils` (MIT), `GridapEmbedded` (MIT), `IBAMR` (BSD-3), `Dendro-5` (MIT), `spgrid_topo_opt` (MIT), `XLB` (Apache-2.0), `Musubi` (BSD-2), `NVIDIA Warp` (Apache-2.0), `Taichi` (Apache-2.0), `Taichi-LBM3D` (MIT), `PicoGK` (Apache-2.0), `deal.II` *(Apache-2.0 w/ LLVM exception — **excluding `p4est`**)* |
| **Weak Copyleft (MPL-2.0 / LGPL)** | **Safe via dynamic linking or file-level separation** (modifications to library files must remain open) | `OpenVDB` (MPL-2.0), `NanoVDB` (MPL-2.0), `fidget` (MPL-2.0), `libfive` core (MPL-2.0), `preCICE` (LGPL-3.0), `ngsxfem` (LGPL-2.1), `MuSpectre` (LGPL-3.0), `Sailfish` (LGPL-3.0) |
| **Strong Copyleft (GPL / AGPL)** | **Incompatible with MIT linking** (must run as separate external process / adapter, e.g., via `preCICE` or file I/O) | `waLBerla` (GPL-3.0), `OpenLB` (GPL-2.0), `VirtualFluids` (GPL-3.0), `TCLB` (GPL-3.0), `LBPM` (GPL-3.0), `Palabos` (**AGPL-3.0**), `p4est` (GPL-2.0), `t8code` (GPL-2.0+) |
| **Non-Commercial / Source-Available** | **Do not integrate** for MIT or commercial products (study published papers/algorithms only) | `FluidX3D` (Custom Non-Commercial) |

> **Key Takeaway on Licensing:** There is a stark asymmetry in the open-source ecosystem: **structural/thermal matrix-free GMG and SDF/Cut-Cell libraries have strong permissive options** (`MFEM`+`libCEED`, `AMReX`, `hypre`, `MLHP`, `NanoVDB`, `fidget`), whereas **almost all mature C++ octree-AMR LBM solvers (`waLBerla`, `OpenLB`, `VirtualFluids`, `Palabos`) are GPL/AGPL**. The only notable permissive GPU LBM library is **Autodesk XLB** (Apache-2.0, Python/JAX/Warp), and the only notable permissive octree LBM is **Musubi** (BSD-2, Fortran CPU).

---

## 4. Recommended Stacks by Engineering Goal

### Stack 1: Fastest Path to a Permissive GPU Prototype (Python + CUDA)
- **Geometry / Sparse Grid:** `NanoVDB` via **NVIDIA Warp** (`wp.Volume`, `fem.Nanogrid`) + `OpenVDB` (preprocessing)
- **Fluid (LBM):** **XLB** (Apache-2.0, Warp backend — runs in the exact same GPU context)
- **Structural / Thermal (GMG):** Custom matrix-free GMG kernels in **NVIDIA Warp** (`warp.fem`) with **Shifted Boundary Method (SBM)** or **AgFEM** for cut-cell accuracy
- **Why:** Zero license friction (Apache-2.0 / MPL-2.0), unified GPU memory for direct CHT/FSI coupling, and native automatic differentiation.

### Stack 2: Production HPC C++ / Multi-GPU Permissive Engine
- **Geometry:** **OpenVDB / NanoVDB** (MPL-2.0) + `fidget` (via Rust FFI, MPL-2.0) for exact analytical SDF evaluation
- **Grid & Thermal Cut-Cell GMG:** **AMReX** (BSD-3: GPU block-structured AMR + Embedded Boundary cut-cells + MLMG)
- **Structural Matrix-Free FEM:** **MFEM + libCEED** (BSD-3/BSD-2) + **hypre** (MIT/Apache-2.0) for coarse-grid AMG; draw cut-cell quadrature/FCM patterns from **MLHP** (MIT)
- **Fluid (LBM):** Write a dedicated permissive C++/CUDA/HIP LBM module directly on **AMReX `MultiFab` boxes** (exploiting AMReX's GPU halo exchange, octree/patch AMR, and SDF EB normals for Bouzidi curved walls!)—solving the GPL LBM gap cleanly while reusing the exact same grid for CHT/FSI.

### Stack 3: Academic / Research Maximum-Capability Coupled Pipeline (GPL-Acceptable)
- **Structural / Thermal:** **deal.II** (Matrix-free GMG on `p4est` octrees + `NonMatching` CutFEM with Ghost Penalty)
- **Fluid:** **waLBerla** (`lbmpy` GPU octree AMR) or **OpenLB** (for turnkey CHT/HLBM)
- **Coupling:** **preCICE** (LGPL-3.0) for partitioned implicit FSI and CHT
- **Why:** Highest algorithmic sophistication immediately off the shelf without writing custom solvers from scratch.

### Stack 4: Clean-Sheet Modern Systems Engine (Rust + WGPU / CUDA)
- **Geometry:** **`fidget`** (MPL-2.0, native Rust JIT SDF + interval octree culling)
- **Core Solver:** Custom **brick-sparse ($8^3$ leaf) octree** data structure (modeled after `NanoVDB` / `AMReX` boxes) powering:
  - Matrix-free mixed-precision GMG (`fp32` V-cycle / `fp64` PCG, Chebyshev-Jacobi smoother) with **AgFEM** or **SBM** on cut cells (drawing on `MLHP` / `GridapEmbedded` / `fieldcraft-fcm`), and
  - In-place streaming (**Esoteric Pull** / **AA-Pattern**) **Cumulant / TRT LBM** with SDF Bouzidi curved walls on the exact same bricks.
- **Why:** Eliminates GPL/C++ dependency bloat, achieves cross-platform GPU execution (Vulkan/Metal/DX12/CUDA), and unlocks tightly coupled single-memory CHT/FSI under a pure MIT license.
