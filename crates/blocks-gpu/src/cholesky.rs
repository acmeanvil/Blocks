//! Exact `f64` dense SPD Cholesky solver (`A = L * L^T`) for the coarsest GMG level (< 2,000 DOFs).

use blocks_core::{BlocksError, Result};

/// Lower-triangular Cholesky factor `L` stored row-major (`n x n`).
#[derive(Clone, Debug)]
pub struct DenseCholesky {
    n: usize,
    l: Vec<f64>,
}

impl DenseCholesky {
    /// Factorize a symmetric positive-definite `n x n` row-major matrix `a`.
    pub fn factorize(n: usize, a: &[f64]) -> Result<Self> {
        if a.len() != n * n {
            return Err(BlocksError::SolverFailure(format!(
                "cholesky matrix size mismatch: {} != {}*{}",
                a.len(),
                n,
                n
            )));
        }
        let mut l = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if sum <= 1e-18 || !sum.is_finite() {
                        return Err(BlocksError::SolverFailure(format!(
                            "cholesky pivot non-positive at row {i}: {sum}"
                        )));
                    }
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        Ok(Self { n, l })
    }

    /// Solve `A x = b` in `O(n^2)` via forward/backward substitution.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.n {
            return Err(BlocksError::SolverFailure(format!(
                "cholesky rhs len {} != {}",
                b.len(),
                self.n
            )));
        }
        let n = self.n;
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            let mut sum = b[i];
            for k in 0..i {
                sum -= self.l[i * n + k] * y[k];
            }
            y[i] = sum / self.l[i * n + i];
        }
        let mut x = vec![0.0f64; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in (i + 1)..n {
                sum -= self.l[k * n + i] * x[k];
            }
            x[i] = sum / self.l[i * n + i];
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_spd_system_to_machine_precision() {
        // 3x3 1D discrete Laplacian (SPD)
        let a = [
            2.0, -1.0, 0.0, //
            -1.0, 2.0, -1.0, //
            0.0, -1.0, 2.0,
        ];
        let b = [1.0, 0.0, 1.0];
        let chol = DenseCholesky::factorize(3, &a).unwrap();
        let x = chol.solve(&b).unwrap();
        // Exact solution: [1.0, 1.0, 1.0]
        for &v in &x {
            assert!((v - 1.0).abs() < 1e-13, "x={x:?}");
        }
    }
}
