//! Shared numerical hygiene used by every solver: finite checks on solution vectors and reported
//! scalars, NaN-safe convergence comparisons, and cooperative cancellation polling.
//!
//! These exist because `x > tol` is `false` for NaN and `f64::max`/`f64::min` silently drop NaN,
//! which lets a diverged solve masquerade as a converged one with zero-valued peaks.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{BlocksError, Result};

/// Fails with [`BlocksError::NonFiniteResult`] if any entry of `values` is NaN or infinite.
pub fn ensure_finite_f32(what: &str, values: &[f32]) -> Result<()> {
    match values.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(BlocksError::NonFiniteResult(format!(
            "{what}: entry {i} of {} is {}",
            values.len(),
            values[i]
        ))),
    }
}

/// Fails with [`BlocksError::NonFiniteResult`] if any entry of `values` is NaN or infinite.
pub fn ensure_finite_f64(what: &str, values: &[f64]) -> Result<()> {
    match values.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(BlocksError::NonFiniteResult(format!(
            "{what}: entry {i} of {} is {}",
            values.len(),
            values[i]
        ))),
    }
}

/// Fails with [`BlocksError::NonFiniteResult`] if any component of any vector is NaN or infinite.
pub fn ensure_finite_vec3(what: &str, values: &[[f32; 3]]) -> Result<()> {
    match values.iter().position(|v| v.iter().any(|c| !c.is_finite())) {
        None => Ok(()),
        Some(i) => Err(BlocksError::NonFiniteResult(format!(
            "{what}: vector {i} of {} is {:?}",
            values.len(),
            values[i]
        ))),
    }
}

/// Fails with [`BlocksError::NonFiniteResult`] if the reported scalar is NaN or infinite.
pub fn ensure_finite_scalar(what: &str, value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(BlocksError::NonFiniteResult(format!("{what} is {value}")))
    }
}

/// NaN-safe convergence test: `true` only when `rel_res <= tol` holds. A NaN residual is
/// **not** converged (unlike `rel_res > tol`, which is `false` for NaN).
#[inline]
pub fn is_converged(rel_res: f64, tol: f64) -> bool {
    !is_unconverged(rel_res, tol)
}

/// NaN-safe non-convergence test, written `!(rel_res <= tol)` on purpose.
#[inline]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn is_unconverged(rel_res: f64, tol: f64) -> bool {
    !(rel_res <= tol)
}

/// Returns [`BlocksError::Cancelled`] if the cooperative cancel flag is set.
/// Iterative loops call this at least once per outer iteration.
#[inline]
pub fn check_cancelled(cancel: Option<&AtomicBool>, stage: &str) -> Result<()> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        Err(BlocksError::Cancelled(stage.to_string()))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_checks_reject_nan_and_inf_and_name_the_quantity() {
        assert!(ensure_finite_f32("u", &[0.0, 1.0, -3.5]).is_ok());
        assert!(ensure_finite_f64("t", &[]).is_ok());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e = ensure_finite_f32("displacement", &[0.0, bad]).unwrap_err();
            assert_eq!(e.code(), "non_finite_result");
            assert!(e.to_string().contains("displacement"));
        }
        assert!(ensure_finite_f64("t", &[1.0, f64::NAN]).is_err());
        assert!(ensure_finite_vec3("v", &[[0.0, 0.0, 0.0], [0.0, f32::NAN, 0.0]]).is_err());
        assert!(ensure_finite_scalar("peak", f64::INFINITY).is_err());
        assert_eq!(ensure_finite_scalar("peak", 2.5).unwrap(), 2.5);
    }

    #[test]
    fn nan_residual_is_never_converged() {
        assert!(is_converged(1e-4, 1e-3));
        assert!(is_converged(1e-3, 1e-3));
        assert!(is_unconverged(2e-3, 1e-3));
        assert!(is_unconverged(f64::NAN, 1e-3));
        assert!(is_unconverged(f64::INFINITY, 1e-3));
        assert!(!is_converged(f64::NAN, 1e-3));
    }

    #[test]
    fn cancel_flag_maps_to_the_cancelled_error() {
        let flag = AtomicBool::new(false);
        assert!(check_cancelled(Some(&flag), "pcg").is_ok());
        assert!(check_cancelled(None, "pcg").is_ok());
        flag.store(true, Ordering::Relaxed);
        let e = check_cancelled(Some(&flag), "pcg iteration 3").unwrap_err();
        assert_eq!(e.code(), "cancelled");
        assert!(e.to_string().contains("pcg iteration 3"));
    }
}
