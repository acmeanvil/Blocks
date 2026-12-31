//! `blocks-gpu`: Cross-platform `wgpu` WGSL compute runtime (Metal / Vulkan / DX12)
//! and deterministic Rayon CPU fallback sharing the exact `8³` brick-sparse layout,
//! `10³` shared-memory halo stencil pattern, hybrid `fp32/fp64` dot-product reductions,
//! and CPU `f64` dense Cholesky coarse-grid solver.

pub mod cholesky;
pub mod cpu;
pub mod wgpu_backend;

use blocks_core::{BackendPreference, Result};
use blocks_grid::BrickGrid;

pub use cholesky::DenseCholesky;
pub use cpu::CpuBackend;
pub use wgpu_backend::{
    GPU_READBACK_TIMEOUT, GpuBufferPlan, GpuLimits, WgpuBackend, is_software_adapter,
};

/// Backend-agnostic compute primitives proved in M0 and consumed by Track A (GMG) & Track B (LBM).
pub trait ComputeBackend: Send + Sync {
    /// Human-readable backend description (e.g., `"wgpu (Apple M3 Max, Metal)"` or `"cpu (Rayon)"`).
    fn name(&self) -> &str;

    fn is_gpu(&self) -> bool;

    /// Evaluates the volume-weighted 7-point scalar Laplacian `(L * x)[i]` across all active `8³` bricks
    /// using the precomputed 27-neighbor `brick_adj` table (GPU uses a `10³` workgroup shared-memory halo tile).
    fn laplacian_7pt_brick(&self, grid: &BrickGrid, x: &[f32]) -> Result<Vec<f32>>;

    /// Hybrid mixed-precision dot product: GPU computes per-brick `fp32` partial sums and CPU
    /// accumulates them in exact `f64` (eliminating `fp32` Krylov orthogonality loss on Metal/WGSL).
    fn dot_f64_hybrid(&self, a: &[f32], b: &[f32]) -> Result<f64>;

    /// `y[i] += alpha * x[i]` in `fp32`.
    fn axpy(&self, y: &mut [f32], x: &[f32], alpha: f32) -> Result<()>;
}

/// Select the best available compute backend according to `BackendPreference`.
pub fn create_backend(pref: BackendPreference) -> Result<Box<dyn ComputeBackend>> {
    match pref {
        BackendPreference::Cpu => Ok(Box::new(CpuBackend::new())),
        BackendPreference::Gpu => Ok(Box::new(WgpuBackend::new()?)),
        BackendPreference::Auto => match WgpuBackend::new() {
            Ok(gpu) => Ok(Box::new(gpu)),
            Err(_) => Ok(Box::new(CpuBackend::new())),
        },
    }
}
