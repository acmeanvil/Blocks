//! D3Q19 discrete velocity set, weights, opposite-direction indices, and equilibrium helpers.

pub const Q: usize = 19;

/// D3Q19 velocity vectors ordered in opposite pairs: `(1,2), (3,4), ..., (17,18)`.
pub const CX: [i32; Q] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
pub const CY: [i32; Q] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
pub const CZ: [i32; Q] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];

pub const W: [f32; Q] = [
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

pub const OPP: [usize; Q] = [
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17,
];

/// Speed of sound squared in lattice units: `c_s^2 = 1/3`.
pub const CS2: f32 = 1.0 / 3.0;

/// Shifted D3Q19 equilibrium `delta_f_eq = f_eq - w_q` (preserves fp32 precision at low Mach).
#[inline]
pub fn eq_shifted(q: usize, drho: f32, u: [f32; 3]) -> f32 {
    let rho = 1.0 + drho;
    let cu = CX[q] as f32 * u[0] + CY[q] as f32 * u[1] + CZ[q] as f32 * u[2];
    let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    W[q] * (drho + rho * (3.0 * cu + 4.5 * cu * cu - 1.5 * u2))
}
