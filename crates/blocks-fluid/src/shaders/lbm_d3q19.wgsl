// D3Q19 Pull-Streaming LBM Kernel with TRT (Lambda = 3/16) + Smagorinsky LES + SDF Bouzidi Curved Walls
// + Guo Body Forcing on the shared 8^3 brick-sparse backbone (`brick_adj` direct neighbor lookup).

const Q: u32 = 19u;
const BRICK_VOL: u32 = 512u;
const EMPTY_BRICK: u32 = 0xFFFFFFFFu;

const NODE_SOLID: u32 = 0u;
const NODE_FLUID: u32 = 1u;
const NODE_VEL_INLET: u32 = 2u;
const NODE_PRES_OUTLET: u32 = 3u;

struct LbmParams {
    num_bricks: u32,
    total_voxels: u32,
    tau_plus: f32,
    smag_cs2: f32,
    force_x: f32,
    force_y: f32,
    force_z: f32,
    inlet_ux: f32,
    inlet_uy: f32,
    inlet_uz: f32,
    outlet_drho: f32,
    periodic_mask: u32, // bit 0 = X, bit 1 = Y, bit 2 = Z
    brick_nx: u32,
    brick_ny: u32,
    brick_nz: u32,
    open_faces: u32, // inlet face code in bits 0..8, outlet in bits 8..16 (2 * axis + is_max)
}

@group(0) @binding(0) var<uniform> params: LbmParams;
@group(0) @binding(1) var<storage, read> brick_adj: array<u32>;
@group(0) @binding(2) var<storage, read> node_type: array<u32>;
@group(0) @binding(3) var<storage, read> wall_q: array<f32>; // [18 * total_voxels] for dirs 1..18
@group(0) @binding(4) var<storage, read> f_src: array<f32>;  // [19 * total_voxels] SoA
@group(0) @binding(5) var<storage, read_write> f_dst: array<f32>;
@group(0) @binding(6) var<storage, read_write> macro_out: array<vec4<f32>>; // (ux, uy, uz, drho)

const CX: array<i32, 19> = array<i32, 19>(0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0);
const CY: array<i32, 19> = array<i32, 19>(0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1);
const CZ: array<i32, 19> = array<i32, 19>(0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1);

const W: array<f32, 19> = array<f32, 19>(
    0.33333334,
    0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556, 0.055555556,
    0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778,
    0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778, 0.027777778
);

const OPP: array<u32, 19> = array<u32, 19>(
    0u, 2u, 1u, 4u, 3u, 6u, 5u, 8u, 7u, 10u, 9u, 12u, 11u, 14u, 13u, 16u, 15u, 18u, 17u
);

fn local_idx(lx: u32, ly: u32, lz: u32) -> u32 {
    return lx + 8u * (ly + 8u * lz);
}

fn neighbor_voxel(bid: u32, lx: i32, ly: i32, lz: i32, ox: i32, oy: i32, oz: i32) -> u32 {
    var nx = lx + ox;
    var ny = ly + oy;
    var nz = lz + oz;
    var dx: u32 = 1u;
    var dy: u32 = 1u;
    var dz: u32 = 1u;
    if (nx < 0) { dx = 0u; nx += 8; } else if (nx >= 8) { dx = 2u; nx -= 8; }
    if (ny < 0) { dy = 0u; ny += 8; } else if (ny >= 8) { dy = 2u; ny -= 8; }
    if (nz < 0) { dz = 0u; nz += 8; } else if (nz >= 8) { dz = 2u; nz -= 8; }
    let nb = brick_adj[bid * 27u + dz * 9u + dy * 3u + dx];
    if (nb == EMPTY_BRICK) {
        return EMPTY_BRICK;
    }
    return nb * BRICK_VOL + local_idx(u32(nx), u32(ny), u32(nz));
}

// Outward-normal sign of an open face from its code (`2 * axis + is_max`).
fn face_outward(code: u32) -> i32 {
    if ((code & 1u) == 0u) {
        return -1;
    }
    return 1;
}

// x: sum of the populations tangential to the face (c . n == 0);
// y: sum of the populations leaving the domain through it (c . n_outward > 0).
fn face_sums(f: ptr<function, array<f32, 19>>, axis: u32, outward: i32) -> vec2<f32> {
    var tangential: f32 = 0.0;
    var leaving: f32 = 0.0;
    for (var q: u32 = 0u; q < Q; q = q + 1u) {
        var c = CX[q];
        if (axis == 1u) { c = CY[q]; } else if (axis == 2u) { c = CZ[q]; }
        let cn = c * outward;
        if (cn == 0) {
            tangential += (*f)[q];
        } else if (cn > 0) {
            leaving += (*f)[q];
        }
    }
    return vec2<f32>(tangential, leaving);
}

fn eq_shifted(q: u32, drho: f32, ux: f32, uy: f32, uz: f32) -> f32 {
    let rho = 1.0 + drho;
    let cu = f32(CX[q]) * ux + f32(CY[q]) * uy + f32(CZ[q]) * uz;
    let u2 = ux * ux + uy * uy + uz * uz;
    return W[q] * (drho + rho * (3.0 * cu + 4.5 * cu * cu - 1.5 * u2));
}

@compute @workgroup_size(64, 1, 1)
fn lbm_step_pull(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let bid = wg_id.x;
    if (bid >= params.num_bricks) {
        return;
    }
    let n_vox = params.total_voxels;

    var k: u32 = tid;
    loop {
        if (k >= BRICK_VOL) {
            break;
        }
        let gi = bid * BRICK_VOL + k;
        let nt = node_type[gi];
        if (nt == NODE_SOLID) {
            macro_out[gi] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            k = k + 64u;
            continue;
        }

        let lx = i32(k & 7u);
        let ly = i32((k >> 3u) & 7u);
        let lz = i32(k >> 6u);

        // 1. Pull streaming with exact SDF Bouzidi curved-wall bounce-back!
        var f: array<f32, 19>;
        f[0] = f_src[gi];
        for (var q: u32 = 1u; q < Q; q = q + 1u) {
            let opp_q = OPP[q];
            let qw = wall_q[(opp_q - 1u) * n_vox + gi];
            if (qw > 0.0) {
                // Wall lies along opp_q at fractional distance qw in (0, 1].
                // Incoming f[q] bounces back from post-collision f_src[opp_q] at gi!
                let f_self_wall = f_src[opp_q * n_vox + gi];
                if (qw < 0.5) {
                    let nb_back = neighbor_voxel(bid, lx, ly, lz, CX[q], CY[q], CZ[q]);
                    var f_back = f_self_wall;
                    if (nb_back != EMPTY_BRICK && node_type[nb_back] != NODE_SOLID) {
                        f_back = f_src[opp_q * n_vox + nb_back];
                    }
                    f[q] = 2.0 * qw * f_self_wall + (1.0 - 2.0 * qw) * f_back;
                } else {
                    let f_self_opp = f_src[q * n_vox + gi];
                    let inv_2q = 0.5 / qw;
                    f[q] = inv_2q * f_self_wall + (1.0 - inv_2q) * f_self_opp;
                }
            } else {
                let nb = neighbor_voxel(bid, lx, ly, lz, -CX[q], -CY[q], -CZ[q]);
                if (nb != EMPTY_BRICK && node_type[nb] != NODE_SOLID) {
                    f[q] = f_src[q * n_vox + nb];
                } else {
                    // Fallback half-way bounce-back on domain edge
                    f[q] = f_src[opp_q * n_vox + gi];
                }
            }
        }

        // 2. Macroscopic moments (with Guo half-step forcing)
        var drho: f32 = 0.0;
        var mx: f32 = 0.0;
        var my: f32 = 0.0;
        var mz: f32 = 0.0;
        for (var q: u32 = 0u; q < Q; q = q + 1u) {
            let fq = f[q];
            drho += fq;
            mx += f32(CX[q]) * fq;
            my += f32(CY[q]) * fq;
            mz += f32(CZ[q]) * fq;
        }
        var rho = max(1.0 + drho, 0.1);
        var ux = (mx + 0.5 * params.force_x) / rho;
        var uy = (my + 0.5 * params.force_y) / rho;
        var uz = (mz + 0.5 * params.force_z) / rho;

        // Open BCs: shifted Zou-He mass/momentum closure on any domain face. `face_sums` returns
        // the populations tangential to the face (x) and those leaving through it (y).
        if (nt == NODE_VEL_INLET) {
            ux = params.inlet_ux;
            uy = params.inlet_uy;
            uz = params.inlet_uz;
            let code = params.open_faces & 0xFFu;
            let axis = min(code / 2u, 2u);
            let outward = face_outward(code);
            let sums = face_sums(&f, axis, outward);
            var u_axis = ux;
            if (axis == 1u) { u_axis = uy; } else if (axis == 2u) { u_axis = uz; }
            let u_in = -f32(outward) * u_axis;
            drho = (sums.x + 2.0 * sums.y + u_in) / max(1.0 - u_in, 0.1);
            rho = max(1.0 + drho, 0.1);
            for (var q: u32 = 0u; q < Q; q = q + 1u) {
                f[q] = eq_shifted(q, drho, ux, uy, uz);
            }
        } else if (nt == NODE_PRES_OUTLET) {
            drho = params.outlet_drho;
            rho = max(1.0 + drho, 0.1);
            let code = (params.open_faces >> 8u) & 0xFFu;
            let axis = min(code / 2u, 2u);
            let outward = face_outward(code);
            let sums = face_sums(&f, axis, outward);
            let u_out = f32(outward) * (sums.x + 2.0 * sums.y - drho) / rho;
            if (axis == 0u) { ux = u_out; } else if (axis == 1u) { uy = u_out; } else { uz = u_out; }
            for (var q: u32 = 0u; q < Q; q = q + 1u) {
                f[q] = eq_shifted(q, drho, ux, uy, uz);
            }
        }

        // 3. TRT + Smagorinsky LES + Bulk-Viscosity Acoustic Damping Collision
        var feq: array<f32, 19>;
        for (var q: u32 = 0u; q < Q; q = q + 1u) {
            feq[q] = eq_shifted(q, drho, ux, uy, uz);
        }

        // Compute non-equilibrium stress tensor Pi_neq (used for both Smagorinsky LES and
        // bulk-viscosity acoustic wave damping, leaving shear viscosity nu untouched!)
        var pxx: f32 = 0.0; var pyy: f32 = 0.0; var pzz: f32 = 0.0;
        var pxy: f32 = 0.0; var pxz: f32 = 0.0; var pyz: f32 = 0.0;
        for (var pair: u32 = 0u; pair < 9u; pair = pair + 1u) {
            let p = pair * 2u + 1u;
            let m = p + 1u;
            let neq_sym = (f[p] + f[m]) - (feq[p] + feq[m]);
            let cx = f32(CX[p]);
            let cy = f32(CY[p]);
            let cz = f32(CZ[p]);
            pxx += neq_sym * cx * cx;
            pyy += neq_sym * cy * cy;
            pzz += neq_sym * cz * cz;
            pxy += neq_sym * cx * cy;
            pxz += neq_sym * cx * cz;
            pyz += neq_sym * cy * cz;
        }

        var tau_eff = params.tau_plus;
        if (params.smag_cs2 > 0.0) {
            let pi_norm = sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz));
            tau_eff = 0.5 * (params.tau_plus + sqrt(params.tau_plus * params.tau_plus + 18.0 * params.smag_cs2 * pi_norm / rho));
        }

        let omega_p = 1.0 / tau_eff;
        var tau_m = 0.1875 / max(tau_eff - 0.5, 1e-4) + 0.5;
        if (params.smag_cs2 > 0.0) {
            tau_m = min(tau_m, 1.0);
        }
        let omega_m = 1.0 / tau_m;
        // Acoustic bulk-viscosity damping: when LES is active, relax isotropic trace(Pi_neq)
        // at omega_bulk = 1.0 instead of omega_p (damps startup acoustic waves ~100x faster
        // with zero change to shear viscosity nu!).
        let trace_pi = pxx + pyy + pzz;
        let bulk_corr = select(0.0, (omega_p - 1.0) * trace_pi * 0.5, params.smag_cs2 > 0.0);

        // Exact TRT + Guo forcing: symmetric part uses (1 - 0.5*omega_p), antisymmetric uses (1 - 0.5*omega_m)!
        let guo_p = 1.0 - 0.5 * omega_p;
        let guo_m = 1.0 - 0.5 * omega_m;

        // Rest population q = 0 (purely symmetric; mass-conserving bulk correction = -bulk_corr * 3*W[0])
        let uf = ux * params.force_x + uy * params.force_y + uz * params.force_z;
        let f_guo0 = guo_p * W[0] * (-3.0 * uf);
        f_dst[gi] = f[0] - omega_p * (f[0] - feq[0]) - bulk_corr * (3.0 * W[0]) + f_guo0;

        // Paired directions 1..18
        for (var pair: u32 = 0u; pair < 9u; pair = pair + 1u) {
            let p = pair * 2u + 1u;
            let m = p + 1u;
            let fp_neq = 0.5 * ((f[p] + f[m]) - (feq[p] + feq[m]));
            let fm_neq = 0.5 * ((f[p] - f[m]) - (feq[p] - feq[m]));

            let cx = f32(CX[p]);
            let cy = f32(CY[p]);
            let cz = f32(CZ[p]);
            let c2 = cx * cx + cy * cy + cz * cz;
            let cu = cx * ux + cy * uy + cz * uz;
            let cf = cx * params.force_x + cy * params.force_y + cz * params.force_z;

            // Hermite 2nd-order isotropic mode H_iso(q) = W[q] * (3*c2 - 3): sums to 0 (mass & momentum conserved!)
            let b_iso = bulk_corr * W[p] * (3.0 * c2 - 3.0);
            let g_sym = guo_p * W[p] * (9.0 * cu * cf - 3.0 * uf);
            let g_anti = guo_m * W[p] * (3.0 * cf);

            f_dst[p * n_vox + gi] = f[p] - omega_p * fp_neq - omega_m * fm_neq + b_iso + g_sym + g_anti;
            f_dst[m * n_vox + gi] = f[m] - omega_p * fp_neq + omega_m * fm_neq + b_iso + g_sym - g_anti;
        }

        macro_out[gi] = vec4<f32>(ux, uy, uz, drho);
        k = k + 64u;
    }
}
