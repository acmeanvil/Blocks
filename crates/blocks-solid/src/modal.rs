//! Fast Modal Frequency Preview via GMG-preconditioned Subspace Iteration.
//!
//! Solves `K * phi = omega^2 * M * phi` for the lowest `n_modes` natural frequencies [Hz]
//! using lumped diagonal nodal mass `M`, our existing Condensed-Q1 (`C3D8I`) GMG-PCG solver
//! as the inverse operator `K^-1`, and exact `f64` Rayleigh–Ritz Jacobi eigensolver on the
//! tiny `m × m` projected subspace!

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{
    BlocksError, Result, check_cancelled, ensure_finite_f32, ensure_finite_f64, is_unconverged,
    progress,
};
use blocks_gpu::WgpuBackend;
use blocks_grid::BrickGrid;
use rayon::prelude::*;

use crate::gmg::SolidHierarchy;
use crate::gpu::SolidGpuOperator;
use crate::model::StructuralProblem;

#[derive(Clone, Debug)]
pub struct ModeSummary {
    pub mode_number: usize,
    pub frequency_hz: f64,
    pub angular_freq_rad_s: f64,
    /// Relative residual of the eigen-pair, `||K phi - lambda M phi||_{K^-1} / (sqrt(lambda)
    /// ||phi||_M)` over the free degrees of freedom, evaluated in `f64`. It bounds the relative
    /// error of `lambda` against the discrete model (so twice that of the frequency).
    pub residual: f64,
    /// `true` only when `residual` is below [`MODAL_RESIDUAL_TOLERANCE`].
    pub converged: bool,
}

#[derive(Clone, Debug)]
pub struct ModalResult {
    pub modes: Vec<ModeSummary>,
    /// Mass-normalized mode shapes (`n_modes` vectors, each of length `3 * num_nodes`).
    pub mode_shapes: Vec<Vec<f32>>,
    /// Integer grid coordinates of the nodes the shapes are given at (same order).
    pub node_grid_coords: Vec<[u32; 3]>,
    pub subspace_iterations: usize,
    /// `true` only when every requested mode met [`MODAL_RESIDUAL_TOLERANCE`] (each mode's own
    /// verdict is in [`ModeSummary::converged`]).
    pub converged: bool,
    /// Largest relative eigenvalue change between the last two subspace iterations.
    pub max_eigen_rel_change: f64,
    /// Worst relative residual of the inner PCG solves in the last subspace iteration.
    pub max_inner_residual: f64,
    pub solve_time_ms: f64,
}

/// Hard cap on the number of modes per request (each mode costs a full PCG solve per subspace
/// iteration and a full-length shape vector).
pub use blocks_core::MAX_MODAL_MODES;
/// Relative eigenvalue change below which subspace iteration is declared converged.
pub const MODAL_EIGEN_TOLERANCE: f64 = 1e-3;
/// Relative residual required of each inner `K y = M x` solve.
pub const MODAL_INNER_TOLERANCE: f64 = 1e-5;
/// Eigen-pair residual below which a mode is reported as converged: the eigenvalue is then
/// within 1% (the frequency within 0.5%) of the discrete model's, and in practice far closer
/// because the eigenvalue error is second order in the residual.
pub const MODAL_RESIDUAL_TOLERANCE: f64 = 1e-2;
const MODAL_MAX_SUBSPACE_ITERATIONS: usize = 24;
/// Extra subspace vectors carried beyond the requested modes; mode `k` converges at the rate
/// `lambda_k / lambda_(n + GUARD + 1)` per iteration.
const MODAL_GUARD_VECTORS: usize = 4;
const MODAL_INNER_MAX_ITERATIONS: usize = 80;

pub struct ModalSolver;

impl ModalSolver {
    /// Compute the lowest `n_modes` natural frequencies and mode shapes on `grid`.
    pub fn solve(
        grid: &BrickGrid,
        problem: &StructuralProblem,
        n_modes: usize,
        gpu: Option<&WgpuBackend>,
    ) -> Result<ModalResult> {
        Self::solve_cancellable(grid, problem, n_modes, gpu, None)
    }

    /// [`Self::solve`] with cooperative cancellation, polled before every inner solve and inside
    /// every inner PCG iteration.
    pub fn solve_cancellable(
        grid: &BrickGrid,
        problem: &StructuralProblem,
        n_modes: usize,
        gpu: Option<&WgpuBackend>,
        cancel: Option<&AtomicBool>,
    ) -> Result<ModalResult> {
        let t0 = Instant::now();
        if n_modes == 0 || n_modes > MAX_MODAL_MODES {
            return Err(BlocksError::InvalidParameter(format!(
                "modal_modes = {n_modes} must lie in 1..={MAX_MODAL_MODES}"
            )));
        }
        problem.validate()?;
        let hier = SolidHierarchy::build(grid, problem)?;
        // A free-free (or under-restrained) model has a singular K and no inverse iteration;
        // loads are irrelevant to a modal solve, so they are not required.
        hier.ensure_well_posed(grid, problem, false)?;
        let fine = &hier.levels[0];
        let n_dofs = fine.num_nodes * 3;
        let n_free = hier.levels[0].constrained.iter().filter(|&&c| !c).count();
        if n_free < n_modes {
            return Err(BlocksError::InvalidParameter(format!(
                "model has {n_free} free DOFs, fewer than the {n_modes} modes requested"
            )));
        }
        let m_sub = (n_modes + MODAL_GUARD_VECTORS).min(n_free);

        // Assemble lumped diagonal nodal mass M_i = sum_{e∋i} (rho * v_e * h^3 / 8)
        let h3 = (grid.voxel_size as f64).powi(3);
        let mut mass_diag = vec![0.0f64; n_dofs];
        for (nodes, &scale) in fine.colored_nodes.iter().zip(fine.colored_scales.iter()) {
            let nodal_m = problem.density_kg_m3 * (scale as f64) * h3 / 8.0;
            for &nid in nodes {
                let d = nid as usize * 3;
                mass_diag[d] += nodal_m;
                mass_diag[d + 1] += nodal_m;
                mass_diag[d + 2] += nodal_m;
            }
        }
        for (i, &c) in fine.constrained.iter().enumerate() {
            if c {
                mass_diag[i] = 0.0;
            }
        }

        let gpu_op = gpu
            .map(|g| {
                SolidGpuOperator::new(
                    g,
                    n_dofs,
                    &fine.elem_ref.k_condensed_f64,
                    &fine.colored_nodes,
                    &fine.colored_scales,
                    fine.color_ranges,
                )
            })
            .transpose()?;

        // Deterministic start vectors with no preferred axis: every displacement component
        // gets each low-order polynomial of the body-normalised coordinates in turn, plus a
        // fixed pseudo-random part so that no start vector is orthogonal to a mode by symmetry.
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for nc in &fine.node_coords {
            for a in 0..3 {
                lo[a] = lo[a].min(nc[a] as f32);
                hi[a] = hi[a].max(nc[a] as f32);
            }
        }
        let mut x_vecs: Vec<Vec<f32>> = (0..m_sub)
            .map(|k| {
                let mut v = vec![0.0f32; n_dofs];
                let (comp, poly) = (k % 3, k / 3);
                for (nid, &nc) in fine.node_coords.iter().enumerate() {
                    let c: [f32; 3] = std::array::from_fn(|a| {
                        2.0 * (nc[a] as f32 - lo[a]) / (hi[a] - lo[a]).max(1.0) - 1.0
                    });
                    let p = match poly {
                        0 => 1.0,
                        1 => c[0],
                        2 => c[1],
                        3 => c[2],
                        4 => c[0] * c[0] + c[1] * c[1] + c[2] * c[2],
                        _ => c[0] * c[1] + c[1] * c[2] + c[2] * c[0],
                    };
                    for a in 0..3 {
                        let d = nid * 3 + a;
                        if fine.constrained[d] {
                            continue;
                        }
                        let noise = start_noise(d as u64, k as u64);
                        v[d] = if a == comp {
                            p + 0.25 * noise
                        } else {
                            0.25 * noise
                        };
                    }
                }
                v
            })
            .collect();
        m_orthonormalize(&mut x_vecs, &mass_diag);

        let mut prev_eigs = vec![0.0f64; n_modes];
        let mut final_eigs = vec![0.0f64; m_sub];
        let mut sub_iters = 0usize;
        let mut max_rel_change = f64::INFINITY;
        let mut max_inner_residual = 0.0f64;
        let mut mode_residuals = vec![f64::INFINITY; n_modes];

        // `K x_k` of the current Ritz vectors (empty before the first Rayleigh-Ritz step).
        let mut kx_vecs: Vec<Vec<f64>> = Vec::new();

        // One pass more than the iteration budget: the last pass only measures the residuals
        // of the final Ritz pairs, so every reported mode has a measured residual.
        for iter in 1..=MODAL_MAX_SUBSPACE_ITERATIONS + 1 {
            sub_iters = iter;
            max_inner_residual = 0.0;
            // 1. Inverse iteration: solve K * Y_j = M * X_j (warm-started with GMG-PCG!)
            let mut y_vecs = Vec::with_capacity(m_sub);
            for xj in &x_vecs {
                let rhs: Vec<f32> = xj
                    .par_iter()
                    .zip(mass_diag.par_iter())
                    .map(|(&xi, &mi)| (mi * xi as f64) as f32)
                    .collect();
                check_cancelled(cancel, "modal subspace iteration")?;
                // The inner PCG reports its own iterations under this stage.
                let (yj, outcome) = hier.solve_pcg(
                    &rhs,
                    None,
                    MODAL_INNER_TOLERANCE,
                    MODAL_INNER_MAX_ITERATIONS,
                    gpu_op.as_ref(),
                    cancel,
                )?;
                max_inner_residual = max_inner_residual.max(outcome.relative_residual);
                y_vecs.push(yj);
            }

            // Residual of the current Ritz pairs `(lambda_k, x_k)`. With `r = K x - lambda M x`
            // the inverse-iteration vector just computed gives `K^-1 r = x - lambda y`, so
            // `||r||_{K^-1}^2 = r . (x - lambda y)` costs no extra solve. Measured in this norm
            // (the one the eigenvalue error bound uses) the residual is not swamped by the
            // f32 rounding of the vectors, which a plain 2-norm of `r` would mostly measure.
            if !kx_vecs.is_empty() {
                for k in 0..n_modes {
                    let lambda = final_eigs[k];
                    let (x, y, kx) = (&x_vecs[k], &y_vecs[k], &kx_vecs[k]);
                    let (rr, xmx) = (0..n_dofs)
                        .into_par_iter()
                        .filter(|&d| mass_diag[d] > 0.0)
                        .map(|d| {
                            let (xd, yd) = (x[d] as f64, y[d] as f64);
                            let r = kx[d] - lambda * mass_diag[d] * xd;
                            (r * (xd - lambda * yd), mass_diag[d] * xd * xd)
                        })
                        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                    mode_residuals[k] = if lambda > 0.0 && xmx > 0.0 {
                        (rr.abs() / (lambda * xmx)).sqrt()
                    } else {
                        f64::INFINITY
                    };
                }
                let worst = mode_residuals.iter().copied().fold(0.0f64, f64::max);
                progress::report(
                    "modal_subspace",
                    iter - 1,
                    Some(MODAL_MAX_SUBSPACE_ITERATIONS),
                    Some(worst),
                );
                if worst < MODAL_RESIDUAL_TOLERANCE || iter > MODAL_MAX_SUBSPACE_ITERATIONS {
                    sub_iters = iter - 1;
                    break;
                }
            }

            // 2. M-orthonormalize Y so projected M_sub = I!
            m_orthonormalize(&mut y_vecs, &mass_diag);

            // 3. Project K_sub[i, j] = Y_i^T * K * Y_j in exact f64 (avoids f32 cancellation on slender modes!)
            let y64_vecs: Vec<Vec<f64>> = y_vecs
                .iter()
                .map(|y| y.iter().map(|&v| v as f64).collect())
                .collect();
            let mut ky_vecs = Vec::with_capacity(m_sub);
            for yj in &y64_vecs {
                let mut ky = vec![0.0f64; n_dofs];
                fine.apply_cpu_f64(yj, &mut ky);
                ky_vecs.push(ky);
            }
            let mut k_sub = vec![0.0f64; m_sub * m_sub];
            for i in 0..m_sub {
                for j in i..m_sub {
                    let val: f64 = y64_vecs[i]
                        .iter()
                        .zip(ky_vecs[j].iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    k_sub[i * m_sub + j] = val;
                    k_sub[j * m_sub + i] = val;
                }
            }

            // 4. Solve tiny symmetric eigenvalue problem K_sub * Q = Q * Lambda via Jacobi rotations!
            ensure_finite_f64("projected modal stiffness", &k_sub)?;
            let (eigs, q_mat) = symmetric_jacobi_eigen(m_sub, &k_sub);
            ensure_finite_f64("modal eigenvalues", &eigs)?;

            // Sort ascending
            let mut order: Vec<usize> = (0..m_sub).collect();
            order.sort_by(|&a, &b| eigs[a].total_cmp(&eigs[b]));

            let mut next_x = Vec::with_capacity(m_sub);
            for (rank, &col) in order.iter().enumerate() {
                final_eigs[rank] = eigs[col].max(0.0);
                let mut v = vec![0.0f32; n_dofs];
                for r in 0..m_sub {
                    let coeff = q_mat[r * m_sub + col] as f32;
                    let yr = &y_vecs[r];
                    for idx in 0..n_dofs {
                        v[idx] += coeff * yr[idx];
                    }
                }
                next_x.push(v);
            }
            x_vecs = next_x;
            // `K x` of the requested Ritz vectors, exact in f64 from the products `K y_r`.
            kx_vecs = order
                .iter()
                .take(n_modes)
                .map(|&col| {
                    (0..n_dofs)
                        .into_par_iter()
                        .map(|d| {
                            (0..m_sub)
                                .map(|r| q_mat[r * m_sub + col] * ky_vecs[r][d])
                                .sum::<f64>()
                        })
                        .collect()
                })
                .collect();

            if iter >= 2 {
                max_rel_change = (0..n_modes)
                    .map(|k| {
                        let e_new = final_eigs[k];
                        let e_old = prev_eigs[k];
                        (e_new - e_old).abs() / e_new.max(1e-12)
                    })
                    .fold(0.0f64, f64::max);
            }
            prev_eigs.copy_from_slice(&final_eigs[..n_modes]);
        }

        let modes: Vec<ModeSummary> = (0..n_modes)
            .map(|k| {
                let omega = final_eigs[k].max(0.0).sqrt();
                let freq = omega / std::f64::consts::TAU;
                ModeSummary {
                    mode_number: k + 1,
                    frequency_hz: freq,
                    angular_freq_rad_s: omega,
                    residual: mode_residuals[k],
                    converged: !is_unconverged(mode_residuals[k], MODAL_RESIDUAL_TOLERANCE),
                }
            })
            .collect();

        for shape in x_vecs.iter().take(n_modes) {
            ensure_finite_f32("mode shape", shape)?;
        }
        let converged = modes.iter().all(|m| m.converged);

        Ok(ModalResult {
            modes,
            mode_shapes: x_vecs.into_iter().take(n_modes).collect(),
            node_grid_coords: fine.node_coords.clone(),
            subspace_iterations: sub_iters,
            converged,
            max_eigen_rel_change: max_rel_change,
            max_inner_residual,
            solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }
}

/// Fixed pseudo-random value in `[-1, 1]` for degree of freedom `d` of start vector `k`
/// (SplitMix64 finaliser): reproducible on every platform.
fn start_noise(d: u64, k: u64) -> f32 {
    let mut z = d
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(k.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x94D0_49BB_1331_11EB);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn m_dot(a: &[f32], b: &[f32], m: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .zip(m.iter())
        .map(|((&ai, &bi), &mi)| (ai as f64) * (bi as f64) * mi)
        .sum()
}

fn m_orthonormalize(vecs: &mut [Vec<f32>], m: &[f64]) {
    for i in 0..vecs.len() {
        // Modified Gram-Schmidt (2 passes for strict M-orthogonality)
        for _ in 0..2 {
            for j in 0..i {
                let proj = m_dot(&vecs[i], &vecs[j], m) as f32;
                let (left, right) = vecs.split_at_mut(i);
                let vj = &left[j];
                let vi = &mut right[0];
                for k in 0..vi.len() {
                    vi[k] -= proj * vj[k];
                }
            }
        }
        let norm = m_dot(&vecs[i], &vecs[i], m).sqrt();
        if norm > 1e-24 {
            let inv = (1.0 / norm) as f32;
            for v in &mut vecs[i] {
                *v *= inv;
            }
        }
    }
}

/// Classic cyclic Jacobi eigensolver for a tiny symmetric `n × n` matrix (`n <= 16`).
/// Returns `(eigenvalues, eigenvectors_col_major_as_row_major_Q)`.
pub(crate) fn symmetric_jacobi_eigen(n: usize, a_in: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut q = vec![0.0f64; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }

    for _ in 0..60 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for r in (p + 1)..n {
                max_off = max_off.max(a[p * n + r].abs());
            }
        }
        if max_off < 1e-13 {
            break;
        }
        for p in 0..n {
            for r in (p + 1)..n {
                let apr = a[p * n + r];
                if apr.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let arr = a[r * n + r];
                let tau = (arr - app) / (2.0 * apr);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apr;
                a[r * n + r] = arr + t * apr;
                a[p * n + r] = 0.0;
                a[r * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != r {
                        let akp = a[k * n + p];
                        let akr = a[k * n + r];
                        a[k * n + p] = c * akp - s * akr;
                        a[p * n + k] = a[k * n + p];
                        a[k * n + r] = s * akp + c * akr;
                        a[r * n + k] = a[k * n + r];
                    }
                    let qkp = q[k * n + p];
                    let qkr = q[k * n + r];
                    q[k * n + p] = c * qkp - s * qkr;
                    q[k * n + r] = s * qkp + c * qkr;
                }
            }
        }
    }

    let eigs = (0..n).map(|i| a[i * n + i]).collect();
    (eigs, q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gmg::StructuralSolver;
    use crate::model::StructuralBc;
    use blocks_core::{Aabb, FeatureRegion, Material};
    use blocks_geometry::{BoxSdf, GeometrySource, IntervalClass};
    use blocks_gpu::ComputeBackend;
    use blocks_grid::{BrickGrid, DomainMode};

    /// Rectangular plate with a central circular hole (Kirsch stress concentration benchmark: K_t ≈ 3.0).
    struct PlateWithHoleSdf {
        half_len: f32,
        half_width: f32,
        half_thick: f32,
        hole_radius: f32,
        regions: Vec<FeatureRegion>,
    }

    impl PlateWithHoleSdf {
        fn new(len: f32, width: f32, thick: f32, hole_radius: f32) -> Self {
            Self {
                half_len: 0.5 * len,
                half_width: 0.5 * width,
                half_thick: 0.5 * thick,
                hole_radius,
                regions: vec![
                    FeatureRegion {
                        id: 1,
                        name: "x_min".into(),
                        entity_ref: Some("b1:F01".into()),
                    },
                    FeatureRegion {
                        id: 2,
                        name: "x_max".into(),
                        entity_ref: Some("b1:F02".into()),
                    },
                    FeatureRegion {
                        id: 3,
                        name: "hole_wall".into(),
                        entity_ref: Some("b1:F03".into()),
                    },
                    FeatureRegion {
                        id: 4,
                        name: "outer_sides".into(),
                        entity_ref: Some("b1:F04".into()),
                    },
                ],
            }
        }
    }

    impl GeometrySource for PlateWithHoleSdf {
        fn bounds(&self) -> Aabb {
            Aabb::new(
                [-self.half_len, -self.half_width, -self.half_thick],
                [self.half_len, self.half_width, self.half_thick],
            )
        }
        fn content_hash(&self) -> u64 {
            0x4185_0001
        }
        fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
            if !aabb.padded(margin).intersects(&self.bounds()) {
                IntervalClass::CompletelyOutside
            } else {
                IntervalClass::Intersecting
            }
        }
        fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
            for (i, &p) in points.iter().enumerate() {
                let qx = p[0].abs() - self.half_len;
                let qy = p[1].abs() - self.half_width;
                let qz = p[2].abs() - self.half_thick;
                let d_box = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2))
                    .sqrt()
                    + qx.max(qy).max(qz).min(0.0);
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let d_hole = self.hole_radius - r; // positive inside hole (void)
                out_phi[i] = d_box.max(d_hole);
            }
        }
        fn feature_regions(&self) -> &[FeatureRegion] {
            &self.regions
        }
        fn tag_boundary_voxels(
            &self,
            points: &[[f32; 3]],
            _normals: &[[f32; 3]],
            _voxel_size: f32,
            out_tags: &mut [u16],
        ) {
            for (i, &p) in points.iter().enumerate() {
                let d_xmin = (p[0] + self.half_len).abs();
                let d_xmax = (self.half_len - p[0]).abs();
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let d_hole = (r - self.hole_radius).abs();
                let d_side = (self.half_width - p[1].abs())
                    .abs()
                    .min((self.half_thick - p[2].abs()).abs());
                out_tags[i] = if d_xmin <= d_xmax && d_xmin <= d_hole && d_xmin <= d_side {
                    1
                } else if d_xmax <= d_hole && d_xmax <= d_side {
                    2
                } else if d_hole <= d_side {
                    3
                } else {
                    4
                };
            }
        }
    }

    #[test]
    fn m2a_benchmark_timoshenko_cantilever_2_and_4_voxels_thick_plus_modal_209hz() {
        // Matches Puzzle's flagship `examples/cantilever`: 200 × 10 × 10 mm steel bar!
        // E = 200 GPa, nu = 0.30, rho = 7850 kg/m^3, F_tip = -100 N
        // Exact Timoshenko tip deflection:
        //   w_bend = F L^3 / (3 E I), w_shear = F L / (kappa G A), kappa = 5/6
        //   I = 0.01^4 / 12 = 8.3333e-10 m^4 -> w_bend = 100 * 0.008 / (3 * 200e9 * 8.3333e-10) = 1.600 mm
        //   First bending mode (Euler-Bernoulli): f1 = (1.8751^2 / (2*pi*L^2)) * sqrt(E I / (rho A)) ≈ 209.6 Hz!
        let mat = Material::structural_steel();
        let e = mat.youngs_modulus_pa.unwrap();
        let nu = mat.poissons_ratio.unwrap();
        let g = e / (2.0 * (1.0 + nu));
        let l = 0.200f64;
        let b = 0.010f64;
        let h_beam = 0.010f64;
        let f_tip = 100.0f64;
        let area = b * h_beam;
        let iz = b * h_beam.powi(3) / 12.0;
        let w_timoshenko =
            f_tip * l.powi(3) / (3.0 * e * iz) + f_tip * l / ((5.0 / 6.0) * g * area);
        let f1_exact = (1.875104f64.powi(2) / (std::f64::consts::TAU * l * l))
            * (e * iz / (mat.density_kg_m3 * area)).sqrt();

        let bar = BoxSdf::new([0.0, 0.0, 0.0], [l as f32, b as f32, h_beam as f32]);
        let bcs = vec![
            StructuralBc::Fixed { region_id: 1 }, // x_min
            StructuralBc::Force {
                region_id: 2, // x_max
                force_n: [0.0, -f_tip, 0.0],
            },
        ];
        let mut prob = StructuralProblem::linear_static(&mat, bcs).unwrap();
        prob.relative_tolerance = 1e-5;
        prob.max_iterations = 80;

        // Test 1: ONLY 2 VOXELS THICK (h = 5 mm) — proves C3D8I eliminates shear locking!
        let grid_2 = BrickGrid::build(&bar, 0.005, DomainMode::SolidOnly).unwrap();
        let res_2 = StructuralSolver::solve(&grid_2, &prob, None, None).unwrap();
        let err_2 = (res_2.max_displacement_m - w_timoshenko).abs() / w_timoshenko;
        eprintln!(
            "M2-A Cantilever (2 voxels thick, h=5mm): w={:.3} mm (Timoshenko {:.3} mm, err {:.2}%), iters={}, time={:.1} ms",
            res_2.max_displacement_m * 1e3,
            w_timoshenko * 1e3,
            err_2 * 100.0,
            res_2.iterations,
            res_2.solve_time_ms
        );
        // Note: 3D clamped cantilever (Puzzle examples/cantilever) deflects ~1.53 mm (4.5% stiffer than
        // 1D Timoshenko 1.603 mm due to root Poisson clamping), and h=5mm adds ±0.5h length quantization.
        assert!(
            err_2 < 0.15,
            "2-voxel cantilever deflection err {:.2}% (shear locking check!)",
            err_2 * 100.0
        );

        // Test 2: 4 VOXELS THICK (h = 2.5 mm) + Warm-Start + GPU parity + Modal (~209 Hz)!
        let grid_4 = BrickGrid::build(&bar, 0.0025, DomainMode::SolidOnly).unwrap();
        let res_4 = StructuralSolver::solve(&grid_4, &prob, None, None).unwrap();
        let err_4 = (res_4.max_displacement_m - w_timoshenko).abs() / w_timoshenko;
        // Exact bending outer-fiber stress at root: sigma_max = M c / I = (F * L) * (h/2) / I = 120 MPa
        let sigma_root_exact = (f_tip * l) * (0.5 * h_beam) / iz;
        let stress_err = (res_4.peak_von_mises_pa - sigma_root_exact).abs() / sigma_root_exact;
        eprintln!(
            "M2-A Cantilever (4 voxels thick, h=2.5mm): w={:.3} mm (exact {:.3} mm, err {:.2}%), peak_vM={:.1} MPa (exact {:.1} MPa, err {:.1}%), iters={}, time={:.1} ms",
            res_4.max_displacement_m * 1e3,
            w_timoshenko * 1e3,
            err_4 * 100.0,
            res_4.peak_von_mises_pa * 1e-6,
            sigma_root_exact * 1e-6,
            stress_err * 100.0,
            res_4.iterations,
            res_4.solve_time_ms
        );
        assert!(
            err_4 < 0.08,
            "4-voxel cantilever deflection err {:.2}% > 8%",
            err_4 * 100.0
        );
        assert!(
            stress_err < 0.20,
            "cantilever bending stress err {:.2}% > 20%",
            stress_err * 100.0
        );

        // Warm-start after 5% load tweak
        let mut prob_warm = prob.clone();
        prob_warm.bcs[1] = StructuralBc::Force {
            region_id: 2,
            force_n: [0.0, -105.0, 0.0],
        };
        let res_warm =
            StructuralSolver::solve(&grid_4, &prob_warm, Some(&res_4.nodal_displacement_m), None)
                .unwrap();
        eprintln!(
            "M2-A Cantilever Warm-Start: iters={} (vs cold {}), time={:.1} ms",
            res_warm.iterations, res_4.iterations, res_warm.solve_time_ms
        );
        assert!(res_warm.iterations <= res_4.iterations);

        // GPU (Apple Silicon Metal) 8-color C3D8I operator parity against CPU f64!
        if let Ok(gpu) = WgpuBackend::new() {
            let hier = crate::gmg::SolidHierarchy::build(&grid_4, &prob).unwrap();
            let fine = &hier.levels[0];
            let gpu_op = crate::gpu::SolidGpuOperator::new(
                &gpu,
                fine.num_nodes * 3,
                &fine.elem_ref.k_condensed_f64,
                &fine.colored_nodes,
                &fine.colored_scales,
                fine.color_ranges,
            )
            .unwrap();
            // Smooth non-equilibrium displacement field (avoids 1e5x zero-residual cancellation on exact solution)
            let mut u_test = vec![0.0f64; fine.num_nodes * 3];
            for (nid, &nc) in fine.node_coords.iter().enumerate() {
                let x = nc[0] as f64 * 0.0025;
                let y = nc[1] as f64 * 0.0025;
                let z = nc[2] as f64 * 0.0025;
                u_test[nid * 3] = 1e-3 * x * x;
                u_test[nid * 3 + 1] = -2e-3 * x * y;
                u_test[nid * 3 + 2] = 1e-3 * z * x;
            }
            let mut f_cpu = vec![0.0f64; u_test.len()];
            fine.apply_cpu_f64(&u_test, &mut f_cpu);
            let f_gpu = gpu_op.apply_f64(&u_test, &fine.constrained).unwrap();
            let mut max_diff = 0.0f64;
            let mut max_ref = 1e-6f64;
            for (&a, &b) in f_cpu.iter().zip(f_gpu.iter()) {
                max_diff = max_diff.max((a - b).abs());
                max_ref = max_ref.max(a.abs());
            }
            let rel = max_diff / max_ref;
            eprintln!(
                "M2-A Cantilever GPU Operator ({}): K*u rel_diff={:.2e}",
                gpu.name(),
                rel
            );
            assert!(rel < 1e-5, "GPU vs CPU operator mismatch {rel}");
        }

        // Modal frequency check against Puzzle's 209 Hz cantilever!
        let modal = ModalSolver::solve(&grid_4, &prob, 3, None).unwrap();
        let f1 = modal.modes[0].frequency_hz;
        let f1_err = (f1 - f1_exact).abs() / f1_exact;
        eprintln!(
            "M2-A Cantilever Modal: f1={:.1} Hz (exact {:.1} Hz, err {:.2}%), f2={:.1} Hz, f3={:.1} Hz, sub_iters={}, time={:.1} ms",
            f1,
            f1_exact,
            f1_err * 100.0,
            modal.modes[1].frequency_hz,
            modal.modes[2].frequency_hz,
            modal.subspace_iterations,
            modal.solve_time_ms
        );
        assert!(
            f1_err < 0.10,
            "first bending mode err {:.2}% > 10%",
            f1_err * 100.0
        );
    }

    #[test]
    fn m2a_benchmark_kirsch_plate_with_hole_stress_concentration_within_20_percent() {
        // Plate with central circular hole under uniaxial tension sigma_0 = 50 MPa:
        // L = 120 mm, W = 60 mm, t = 6 mm, R = 6 mm (D/W = 0.2 -> finite-width Roark K_t ≈ 3.14)
        let mat = Material::aluminum_6061_t6();
        let sigma_0 = 50e6f64; // 50 MPa nominal
        #[allow(clippy::approx_constant)] // a stress-concentration factor, not pi
        let kt_finite = 3.14f64; // Roark / Howland finite-width plate D/W = 0.2 (nominal sigma_0 basis)
        let peak_expected = kt_finite * sigma_0;

        let plate = PlateWithHoleSdf::new(0.120, 0.060, 0.006, 0.006);
        let grid = BrickGrid::build(&plate, 0.0015, DomainMode::SolidOnly).unwrap();
        let bcs = vec![
            StructuralBc::Fixed { region_id: 1 }, // x_min fixed
            StructuralBc::Traction {
                region_id: 2, // x_max tension +50 MPa
                traction_pa: [sigma_0, 0.0, 0.0],
            },
        ];
        let mut prob = StructuralProblem::linear_static(&mat, bcs).unwrap();
        prob.relative_tolerance = 1e-3;

        let res = StructuralSolver::solve(&grid, &prob, None, None).unwrap();
        // Find peak recovered stress specifically around the hole (|x| < 15 mm)
        let hole_hotspot = res
            .hotspots
            .iter()
            .find(|h| h.position_m[0].abs() < 0.015)
            .or_else(|| res.hotspots.first())
            .expect("at least one hotspot");
        let kt_num = hole_hotspot.value_si / sigma_0;
        let err = (hole_hotspot.value_si - peak_expected).abs() / peak_expected;

        eprintln!(
            "M2-A Kirsch Plate w/ Hole: peak={:.1} MPa (K_t={:.2} vs Roark {:.2}, err {:.1}%), hotspot_region={:?}/{:?}, iters={}, time={:.1} ms",
            hole_hotspot.value_si * 1e-6,
            kt_num,
            kt_finite,
            err * 100.0,
            hole_hotspot.region_name,
            hole_hotspot.entity_ref,
            res.iterations,
            res.solve_time_ms
        );
        assert!(
            err < 0.20,
            "Kirsch stress concentration err {:.1}% > 20% (K_t={kt_num:.2})",
            err * 100.0
        );
    }
}
