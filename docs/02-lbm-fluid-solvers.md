# 02 — Lattice Boltzmann Method (LBM) Fluid Solvers

## 1. Architectural Foundations

The **Lattice Boltzmann Method (LBM)** solves the discrete Boltzmann equation on a Cartesian voxel lattice rather than discretizing the macroscopic Navier-Stokes equations directly. It is uniquely suited to voxel engineering workflows because:
1. **Explicit, Strictly Local Operations:** Every timestep consists of a local algebraic **collision** step and a nearest-neighbor **streaming** step—zero global pressure-Poisson linear solves (unlike incompressible FVM/FEM CFD).
2. **Trivial Geometry Ingestion:** Complex CAD/SDF/CT-scan geometries map directly onto solid/fluid voxel masks or sub-voxel wall-distance fractions (`q`-values) with zero body-fitted volume meshing.
3. **Near-Ideal GPU & HPC Scaling:** Because collision+streaming has high arithmetic locality and regular memory access, well-engineered GPU LBM codes achieve 70–90% of peak VRAM bandwidth (1–10+ GLUPS — Giga Lattice Updates Per Second — on a single modern GPU).

### Key Architectural Choices in Engineering LBM

| Design Axis | Options & Engineering Implications |
| :--- | :--- |
| **Velocity Set (Stencil)** | **D3Q19** (19 populations/cell: lowest memory, standard for moderate Re / internal flows) vs **D3Q27** (27 populations/cell: superior rotational isotropy and stability for high-Re turbulence, aeroacoustics, and LES). |
| **Collision Operator** | **BGK** (single relaxation time; unstable at low viscosity / high Re) $\to$ **TRT** (two relaxation times; exact wall location for bounce-back) $\to$ **MRT / Cascaded / Cumulant / Entropic (KBC)** (essential for engineering high-Re turbulent flows and LES without numerical blow-up). |
| **Memory & Streaming Scheme** | Traditional two-grid (A-B) doubles memory (~152–216 bytes/cell in `fp32` D3Q19). Modern GPU solvers use **in-place streaming** (**AA-Pattern** or **Esoteric Pull / Esoteric Twist**) + **Structure-of-Arrays (SoA)** + optional **FP16/FP32 mixed storage** (cutting footprint to ~40–55 bytes/cell). |
| **Grid Refinement (AMR)** | Uniform grids waste massive memory in far-field external aerodynamics. **Octree / Block-Structured AMR** (acoustic scaling $\Delta t \propto \Delta x$ or diffusive scaling $\Delta t \propto \Delta x^2$) concentrates resolution in boundary layers and wakes (`waLBerla`, `VirtualFluids`, `Musubi`). |
| **Curved Wall Boundaries** | Simple bounce-back creates staircasing errors ($O(h)$ accuracy, poor drag/wall-shear). Engineering accuracy requires **Interpolated Bounce-Back (Bouzidi / Yu / Grad)** using exact **SDF ray-intersection fractions** $q \in (0, 1]$, or **Immersed Boundary Method (IBM)** for moving/deforming FSI surfaces. |
| **Thermal / Conjugate Heat Transfer (CHT)** | Either **Dual-Distribution LBM** (second D3Q7 lattice for temperature/enthalpy) or **Hybrid LBM + Finite-Difference/Finite-Volume** advection-diffusion solver on the same voxel grid (often lower memory and easier to couple to solid conduction GMG). |
| **Fundamental Limitations** | Weakly compressible (low Mach number $Ma \lesssim 0.3$; supersonic/transonic compressible LBM remains niche/expensive); explicit CFL time-stepping requires small $\Delta t$ for stiff low-Re creeping flows; boundary-layer resolution at very high $Re > 10^6$ requires wall-modeled LES (WMLES) + multi-level AMR to keep voxel counts tractable. |

---

## 2. Open-Source Library Survey

### 2.1 Flagship HPC & Multi-Physics C++ Frameworks

#### **waLBerla (+ `lbmpy` / `pystencils`)**
- **Repository:** [i10git.cs.fau.de/walberla/walberla](https://i10git.cs.fau.de/walberla/walberla) (GitHub mirror: `walberla/walberla`) | `lbmpy` / `pystencils`
- **Language / Backends:** C++20 + Python symbolic code generation; MPI, OpenMP, CUDA, HIP, SIMD
- **License:** **GPL-3.0**
- **Domains Covered:** External/internal turbulent CFD (LES, cumulant/TRT/MRT), free-surface flows, particulate flows & FSI (via coupled `MESA-PD` rigid-body DEM engine), thermal/phase-field flows, biofluids.
- **Architecture:** Massively parallel **forest-of-octrees block-structured AMR** (`blockforest`) paired with symbolic metaprogramming (`lbmpy` $\to$ `pystencils`) that auto-generates fused, architecture-tuned CUDA/HIP/AVX-512 C++ kernels (supporting AA-pattern / EsoTwist in-place streaming).
- **Strengths:**
  - Gold standard for **multi-level octree AMR + GPU scaling** (demonstrated across thousands of GPUs on exascale supercomputers).
  - Code-generation pipeline (`lbmpy`) lets researchers derive advanced collision operators (cumulant, entropic, thermal) symbolically and compile directly to peak-bandwidth GPU kernels.
  - Strong coupled FSI/particulate physics and proven `preCICE` coupling workflows.
- **Weaknesses:**
  - **GPL-3.0** license restricts embedding inside proprietary or MIT-licensed commercial engines.
  - Complex C++ + Python codegen build toolchain with a steep learning curve.

#### **OpenLB**
- **Repository:** [gitlab.com/openlb/release](https://gitlab.com/openlb/release) (Website: [openlb.net](https://www.openlb.net))
- **Language / Backends:** C++20; MPI, OpenMP, AVX SIMD, NVIDIA CUDA, SYCL (HIP/Intel)
- **License:** **GPL-2.0**
- **Domains Covered:** Turbulent CFD (LES/WMLES), **thermal flows & Conjugate Heat Transfer (CHT)**, porous media, multiphase/free-surface, particulate & resolved-body FSI (**HLBM** — Homogenized LBM), advection-diffusion, adjoint topology optimization.
- **Architecture:** Platform-transparent C++ expression-template architecture (`SuperLattice`, `BlockLattice`) separating physics descriptors/operators from memory layout and execution backends (CPU/SIMD/CUDA/SYCL).
- **Strengths:**
  - Richest turnkey **engineering multiphysics catalog** in open-source LBM—especially strong for **CHT**, porous media, and resolved immersed particles (HLBM).
  - Mature multi-GPU MPI scaling with active releases, annual spring school, and strong academic/industrial validation.
  - Native STL/analytical indicator (SDF-like functor) geometry pipeline with Bouzidi curved-wall boundaries.
- **Weaknesses:**
  - **GPL-2.0** copyleft license.
  - Adaptive mesh refinement (AMR) is less mature and less flexible than `waLBerla` or `VirtualFluids` (traditionally focused on uniform or static multi-block grids).
  - Heavy C++ template metaprogramming leads to long compile times.

#### **Palabos**
- **Repository:** [gitlab.com/unigespc/palabos](https://gitlab.com/unigespc/palabos)
- **Language / Backends:** C++; MPI, OpenMP, GPU offloading via **C++ Standard Parallelism (`stdpar`)**
- **License:** **AGPL-3.0**
- **Domains Covered:** Internal/external CFD, multiphase/free-surface flows, thermal flows, blood/cellular biofluids (*HemoCell*), coupled DEM (*LBDEMcoupling*), immersed boundary FSI.
- **Architecture:** Clean object-oriented multi-block Cartesian C++ framework using generic data processors and atomic blocks; modernized GPU port leverages C++ `std::execution::par_unseq` (`stdpar`) rather than hand-written CUDA.
- **Strengths:**
  - Very clean, modular C++ API; widely adopted in biofluid mechanics and multiphase research ecosystems.
  - `stdpar` GPU strategy keeps a single portable C++ codebase across CPUs and NVIDIA GPUs.
- **Weaknesses:**
  - **AGPL-3.0** is the most restrictive copyleft license (triggers source disclosure even over SaaS/cloud network use).
  - Limited dynamic octree AMR compared to `waLBerla`/`VirtualFluids`.
  - Higher memory footprint and lower raw GPU throughput than bespoke in-place streaming GPU solvers.

#### **VirtualFluids**
- **Repository:** [github.com/irmb/VirtualFluids](https://github.com/irmb/VirtualFluids)
- **Language / Backends:** C++, CUDA, Python bindings; MPI + multi-GPU CUDA
- **License:** **GPL-3.0**
- **Domains Covered:** High-Reynolds external aerodynamics (automotive, wind engineering, atmospheric boundary layer), turbulent thermal flows, multiphase, acoustics, FSI.
- **Architecture:** Purpose-built **multi-GPU octree/hierarchical grid refinement LBM** (developed by TU Braunschweig, home of the **Cumulant LBM** collision model), featuring Esoteric Twist in-place streaming and interpolated curved-wall boundaries.
- **Strengths:**
  - Reference implementation of **Cumulant LBM** (best-in-class high-Re numerical stability) combined with production-grade multi-level GPU grid refinement.
  - Designed specifically for large-scale engineering aerodynamics with wall models and complex STL geometries.
- **Weaknesses:**
  - **GPL-3.0** license.
  - CUDA-centric GPU backend (limited AMD/Apple GPU support); smaller external contributor community than OpenLB/waLBerla.

---

### 2.2 High-Efficiency Single-Node, Differentiable & Specialized GPU LBM Solvers

#### **XLB (Autodesk Research)**
- **Repository:** [github.com/Autodesk/XLB](https://github.com/Autodesk/XLB)
- **Language / Backends:** Python with **JAX** and **NVIDIA Warp** backends; multi-GPU distributed scaling
- **License:** **Apache-2.0** (Permissive!)
- **Domains Covered:** Single-phase & multiphase CFD, internal/external aerodynamics, immersed boundaries, **differentiable CFD**, shape/topology optimization, physics-ML surrogate training.
- **Architecture:** Clean, modular LBM library compiling collision (BGK, KBC/entropic, MRT), streaming, and boundary operators to XLA (JAX) or CUDA (NVIDIA Warp) kernels; supports out-of-core/multi-GPU scaling and reverse-mode autodiff.
- **Strengths:**
  - **Apache-2.0 permissive license** backed by Autodesk Research—rare among high-performance GPU LBM solvers.
  - Dual **NVIDIA Warp** backend means it shares the exact same GPU runtime and `wp.Volume`/NanoVDB ecosystem as `warp.fem` (making coupled structural/thermal + LBM prototypes remarkably clean).
  - Differentiable end-to-end for inverse design and aerodynamic optimization.
- **Weaknesses:**
  - Primarily uniform Cartesian grids (lacks production multi-level octree AMR like `waLBerla` or `VirtualFluids`).
  - Younger ecosystem with narrower turnkey multiphysics (e.g., CHT, WMLES) than OpenLB/VirtualFluids.

#### **FluidX3D**
- **Repository:** [github.com/ProjectPhysX/FluidX3D](https://github.com/ProjectPhysX/FluidX3D)
- **Language / Backends:** C++ / OpenCL (runs across NVIDIA, AMD, Intel, Apple Silicon, CPUs); multi-GPU support
- **License:** **Custom Non-Commercial / Source-Available** (**NOT OSI Open Source** — prohibits commercial/proprietary/military use without a separate license)
- **Domains Covered:** External aerodynamics, free-surface flows (VoF-LBM splashes, waves, pouring), thermal convection, moving immersed boundaries (IBM), real-time interactive CFD visualization.
- **Architecture:** Hyper-optimized uniform-grid GPU LBM using **Esoteric Pull** in-place streaming, custom **FP16S / FP16C** compressed population storage (~55 bytes/cell total in FP32-compute/FP16-store), and built-in GPU ray-traced visualization.
- **Strengths:**
  - Unmatched single-GPU memory efficiency and raw speed (billions of cells on multi-GPU workstations) across **all GPU vendors** via OpenCL.
  - Excellent architectural reference for compressed in-place streaming (`Esoteric Pull` + FP16 storage) and free-surface LBM.
- **Weaknesses:**
  - **Non-commercial license is a hard blocker** for integration into MIT-licensed or commercial engineering software.
  - Uniform grid only (no octree AMR); limited to single-node memory capacity.

#### **Musubi (APES Suite)**
- **Repository:** [github.com/apes-suite/musubi](https://github.com/apes-suite/musubi)
- **Language / Backends:** Fortran 2008; MPI (CPU HPC)
- **License:** **BSD-2-Clause** (permissive!)
- **Domains Covered:** Incompressible/weakly compressible CFD, multispecies/multicomponent flows, electrokinetics, acoustics, complex porous/internal geometries.
- **Architecture:** Octree-based LBM built directly on the **`treelm`** space-filling-curve octree mesh library (`Seeder` generates octrees from STL/primitives).
- **Strengths:**
  - One of the very few **BSD-licensed octree-AMR LBM** solvers with proven extreme CPU HPC scaling.
  - Clean octree-native architecture (`treelm`) that only allocates active fluid octants (excellent for sparse internal pipe/manifold networks).
- **Weaknesses:**
  - Modern Fortran codebase with **no mature GPU acceleration** (CPU/MPI focused), making workstation performance much slower than CUDA/OpenCL solvers.

#### **TCLB (Templated CUDA Lattice Boltzmann)**
- **Repository:** [github.com/CFD-GO/TCLB](https://github.com/CFD-GO/TCLB)
- **Language / Backends:** C++, CUDA, MPI, R (model generation templates)
- **License:** **GPL-3.0**
- **Domains Covered:** Thermal flows, multiphase (phase-field/color-gradient), non-Newtonian, electrokinetic, shallow water, and **adjoint-based fluid topology optimization**.
- **Architecture:** XML/R template engine generates specialized CUDA/MPI LBM models including automatic discrete adjoints for optimization.
- **Strengths:**
  - Strong built-in support for **discrete adjoints and fluid/thermal topology optimization**.
  - Good multi-GPU MPI+CUDA performance.
- **Weaknesses:**
  - **GPL-3.0** license; uniform grids only; unconventional R-based code generation pipeline.

#### **LBPM (Lattice Boltzmann Methods for Porous Media)**
- **Repository:** [github.com/OPM/LBPM](https://github.com/OPM/LBPM)
- **Language / Backends:** C++, CUDA, HIP, MPI
- **License:** **GPL-3.0**
- **Domains Covered:** Digital rock physics, single- and multiphase flow (color-gradient), reactive transport in voxelized CT-scan porous media.
- **Strengths:** Purpose-built for billion-voxel 3D CT-scan/microstructure permeability and two-phase drainage/imbibition analysis on GPU supercomputers.
- **Weaknesses:** Narrowly specialized to porous media; GPL-3.0; no structural/general aerodynamics tooling.

#### **Lettuce**, **Taichi-LBM3D**, and **Sailfish** *(Lightweight / Prototyping)*
- **Lettuce** ([github.com/lettucecfd/lettuce](https://github.com/lettucecfd/lettuce), MIT): PyTorch-based differentiable GPU LBM for ML-CFD research and rapid prototyping. Easy to read, but high framework overhead vs native CUDA/Warp.
- **Taichi-LBM3D** ([github.com/yjhp1016/taichi_LBM3D](https://github.com/yjhp1016/taichi_LBM3D), MIT): Compact cross-platform (CUDA/Vulkan/Metal) Taichi 3D single/multiphase LBM reference implementation. Great starting template for MIT-compatible custom solvers; uniform grid only.
- **Sailfish** ([github.com/sailfish-team/sailfish](https://github.com/sailfish-team/sailfish), LGPL-3.0): Early Python-to-CUDA/OpenCL codegen LBM; historically influential, now largely superseded by `lbmpy`/`waLBerla` and `XLB`.

---

## 3. Comparative Summary Table

| Library | Language / Backend | Grid / AMR | Collision Models | Thermal / CHT | Curved Wall / IBM | License | Best Fit |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **waLBerla** | C++ / Python (`lbmpy`), CUDA/HIP/MPI | **Octree Block AMR** | BGK, TRT, MRT, Cumulant, Entropic | Yes | Bouzidi, IBM, MESA-PD | **GPL-3.0** | Exascale AMR CFD & FSI |
| **OpenLB** | C++, CUDA/SYCL/MPI | Multi-block (limited AMR) | BGK, TRT, MRT, Smagorinsky/LES | **Strong (CHT)** | Bouzidi, HLBM | **GPL-2.0** | Engineering multiphysics & CHT |
| **Palabos** | C++, MPI / `stdpar` GPU | Multi-block | BGK, TRT, MRT, RLB | Yes | IBM, off-lattice | **AGPL-3.0** | Biofluids & DEM coupling |
| **VirtualFluids** | C++ / CUDA / Python, MPI | **Multi-level GPU AMR** | **Cumulant**, BGK, K17 | Yes | Interpolated BB, WMLES | **GPL-3.0** | High-Re external aerodynamics |
| **XLB** | Python (JAX / **Warp**), Multi-GPU | Uniform | BGK, KBC, MRT | Basic | Bouzidi, IBM | **Apache-2.0** | Permissive GPU & differentiable CFD |
| **FluidX3D** | C++ / OpenCL (All GPUs) | Uniform (FP16/EsoPull) | SRT/TRT | Yes | IBM, Free-surface | **Non-Commercial** | Academic single-node speed benchmark |
| **Musubi** | Fortran / MPI (CPU) | **Octree (`treelm`)** | BGK, TRT, MRT | Yes | Bouzidi | **BSD-2-Clause** | Permissive CPU octree sparse LBM |
| **TCLB** | C++ / CUDA / MPI / R | Uniform | BGK, MRT, Cumulant | Yes | Basic / Adjoint | **GPL-3.0** | Fluid/thermal topology optimization |
| **LBPM** | C++ / CUDA / HIP / MPI | Uniform | MRT, Color-Gradient | Limited | Voxel mask | **GPL-3.0** | Digital rock / porous media |
| **Taichi-LBM3D** | Python (Taichi: CUDA/Metal/Vulkan) | Uniform | BGK, MRT | Basic | Bounce-back | **MIT** | Cross-platform prototype / template |
