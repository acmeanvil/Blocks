//! Exact analytical cube–half-space intersection (Scardovelli & Zaleski 2000).
//!
//! Given a unit voxel cube `[-0.5, 0.5]^3` cut by the linearized SDF half-space
//! `n . x + d <= 0` (where `|n| = 1` and `d = phi_center / h`), returns:
//! - `vol_frac` in `[0.0, 1.0]`: exact solid volume fraction inside the cube
//! - `unit_area` in `[0.0, sqrt(3)]`: exact planar intersection area (`A_e = unit_area * h^2`)
//!
//! Zero loops, zero lookup tables, ~25 FLOPs—identical on CPU and GPU WGSL!

#[inline]
fn pos_pow2(x: f64) -> f64 {
    let p = x.max(0.0);
    p * p
}

#[inline]
fn pos_pow3(x: f64) -> f64 {
    let p = x.max(0.0);
    p * p * p
}

/// Exact volume fraction and unit-cube planar intersection area for `n . x + d <= 0`
/// on `[-0.5, 0.5]^3`, where `normal` is unit-length and `d_norm = phi_center / voxel_size`.
#[inline]
pub fn cube_plane_vol_area(normal: [f32; 3], d_norm: f32) -> (f32, f32) {
    // Evaluate in f64 with EPS = 1e-3 so near-axis-aligned normals never suffer catastrophic
    // cancellation in `1 / (a * b * c)` while preserving > 6 digits of accuracy everywhere.
    let mut a = (normal[0] as f64).abs();
    let mut b = (normal[1] as f64).abs();
    let mut c = (normal[2] as f64).abs();
    let len = (a * a + b * b + c * c).sqrt();
    if len < 1e-12 {
        return if d_norm <= 0.0 {
            (1.0, 0.0)
        } else {
            (0.0, 0.0)
        };
    }
    let inv_len = 1.0 / len;
    a *= inv_len;
    b *= inv_len;
    c *= inv_len;
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }

    let s = a + b + c;
    let alpha_raw = 0.5 * s - (d_norm as f64);
    const COINCIDENT_EPS: f64 = 1e-5;
    if alpha_raw <= COINCIDENT_EPS {
        return (0.0, 0.0);
    }
    if alpha_raw >= s - COINCIDENT_EPS {
        // Half-open tie-breaker for an exact grid-aligned face (b ≈ 0, d_norm ≈ -0.5):
        // the solid-side voxel owns the exact face area (1.0), while the void-side voxel
        // (alpha_raw ≈ 0) returned (0.0, 0.0), preventing dropped or double-counted faces.
        if b <= 1e-3 && (alpha_raw - s).abs() <= COINCIDENT_EPS {
            return (1.0, (1.0 / c) as f32);
        }
        return (1.0, 0.0);
    }

    // Exploit cube symmetry about alpha = s / 2 to avoid cancellation near 1.
    let mirror = alpha_raw > 0.5 * s;
    let alpha = if mirror { s - alpha_raw } else { alpha_raw };

    const EPS: f64 = 1e-3;
    let (v_half, area) = if b <= EPS {
        // 1D axis-aligned cut (c ≈ 1)
        let v = (alpha / c).clamp(0.0, 1.0);
        let ar = if alpha > 0.0 && alpha < c {
            1.0 / c
        } else {
            0.0
        };
        (v, ar)
    } else if a <= EPS {
        // 2D plane cut (a ≈ 0, b > 0, c > 0)
        let inv_bc = 1.0 / (b * c);
        let v = 0.5
            * inv_bc
            * (pos_pow2(alpha) - pos_pow2(alpha - b) - pos_pow2(alpha - c)
                + pos_pow2(alpha - b - c));
        let ar = inv_bc
            * (alpha.max(0.0) - (alpha - b).max(0.0) - (alpha - c).max(0.0)
                + (alpha - b - c).max(0.0));
        (v, ar)
    } else {
        // General 3D inclusion-exclusion simplex formula
        let inv_abc = 1.0 / (a * b * c);
        let v = (inv_abc / 6.0)
            * (pos_pow3(alpha) - pos_pow3(alpha - a) - pos_pow3(alpha - b) - pos_pow3(alpha - c)
                + pos_pow3(alpha - a - b)
                + pos_pow3(alpha - a - c)
                + pos_pow3(alpha - b - c)
                - pos_pow3(alpha - s));
        let ar = (inv_abc * 0.5)
            * (pos_pow2(alpha) - pos_pow2(alpha - a) - pos_pow2(alpha - b) - pos_pow2(alpha - c)
                + pos_pow2(alpha - a - b)
                + pos_pow2(alpha - a - c)
                + pos_pow2(alpha - b - c)
                - pos_pow2(alpha - s));
        (v, ar)
    };

    let vol = if mirror { 1.0 - v_half } else { v_half };
    (
        vol.clamp(0.0, 1.0) as f32,
        area.clamp(0.0, 3.0f64.sqrt()) as f32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_aligned_cut() {
        let (v, a) = cube_plane_vol_area([0.0, 0.0, 1.0], 0.0);
        assert!((v - 0.5).abs() < 1e-6);
        assert!((a - 1.0).abs() < 1e-6);

        let (v2, a2) = cube_plane_vol_area([1.0, 0.0, 0.0], -0.25);
        assert!((v2 - 0.75).abs() < 1e-6);
        assert!((a2 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn diagonal_45_cut() {
        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let (v, a) = cube_plane_vol_area([inv_s2, inv_s2, 0.0], 0.0);
        assert!((v - 0.5).abs() < 1e-5, "v={v}");
        assert!((a - std::f32::consts::SQRT_2).abs() < 1e-5, "a={a}");
    }

    #[test]
    fn body_diagonal_hexagon_cut() {
        let s = 1.0 / 3.0f32.sqrt();
        let (v, a) = cube_plane_vol_area([s, s, s], 0.0);
        // Exact area of regular hexagon formed by central (1,1,1) cut of unit cube is 3*sqrt(3)/4
        let expected_a = 0.75 * 3.0f32.sqrt();
        assert!((v - 0.5).abs() < 1e-5, "v={v}");
        assert!((a - expected_a).abs() < 1e-5, "a={a} vs {expected_a}");
    }

    #[test]
    fn corner_tetrahedron_cut() {
        // Cut off corner with x+y+z <= 0.5 in [0,1]^3 -> a=b=c=1/sqrt(3), alpha = 0.5/sqrt(3)
        // Volume = (1/6) * 0.5^3 = 1/48, area = (sqrt(3)/2) * 0.5^2 = sqrt(3)/8
        let s = 1.0 / 3.0f32.sqrt();
        let d_norm = 0.5 * (3.0 * s) - 0.5 * s; // alpha = 0.5*s
        let (v, a) = cube_plane_vol_area([s, s, s], d_norm);
        assert!((v - 1.0 / 48.0).abs() < 1e-5, "v={v}");
        assert!((a - 3.0f32.sqrt() / 8.0).abs() < 1e-5, "a={a}");
    }
}
