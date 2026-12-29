// Matrix-free Thermal FVM operator & damped Jacobi smoother on 8^3 bricks (10^3 shared-memory halo).
// Identical physics to `operator.rs::face_conductance_factor` for bit-for-bit GPU/CPU parity.

const EMPTY_BRICK: u32 = 0xFFFFFFFFu;
const BRICK_VOL: u32 = 512u;

struct ThermalParams {
    num_bricks: u32,
    k_h: f32,
    omega: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: ThermalParams;
@group(0) @binding(1) var<storage, read> brick_adj: array<u32>;
@group(0) @binding(2) var<storage, read> active_vol: array<f32>;
@group(0) @binding(3) var<storage, read> abs_normal: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> diag_bc: array<f32>;
@group(0) @binding(5) var<storage, read> x_in: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_out: array<f32>;

var<workgroup> tile_x: array<f32, 1000>;
var<workgroup> tile_v: array<f32, 1000>;
var<workgroup> tile_nx: array<f32, 1000>;
var<workgroup> tile_ny: array<f32, 1000>;
var<workgroup> tile_nz: array<f32, 1000>;

fn tile_idx(tx: u32, ty: u32, tz: u32) -> u32 {
    return tx + 10u * (ty + 10u * tz);
}

fn local_idx(lx: u32, ly: u32, lz: u32) -> u32 {
    return lx + 8u * (ly + 8u * lz);
}

fn face_cond(vi: f32, ni: f32, vj: f32, nj: f32) -> f32 {
    let ti = select(0.0, ni, vi < 0.999);
    let tj = select(0.0, nj, vj < 0.999);
    let ap_i = select(1.0, 1.0 - (1.0 - ti) * (1.0 - vi), vi < 0.999);
    let ap_j = select(1.0, 1.0 - (1.0 - tj) * (1.0 - vj), vj < 0.999);
    let d_i = select(0.5, 0.5 * (1.0 - ti + ti * vi), vi < 0.999);
    let d_j = select(0.5, 0.5 * (1.0 - tj + tj * vj), vj < 0.999);
    return min(ap_i, ap_j) / max(d_i + d_j, 0.25);
}

@compute @workgroup_size(64, 1, 1)
fn thermal_apply_brick(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let bid = wg_id.x;
    if (bid >= params.num_bricks) {
        return;
    }
    let adj_base = bid * 27u;

    // Load 10x10x10 padded halo tile cooperatively
    var t: u32 = tid;
    loop {
        if (t >= 1000u) {
            break;
        }
        let tx = t % 10u;
        let ty = (t / 10u) % 10u;
        let tz = t / 100u;

        var dx: u32 = 1u;
        var lx: u32 = tx - 1u;
        if (tx == 0u) { dx = 0u; lx = 7u; }
        else if (tx == 9u) { dx = 2u; lx = 0u; }

        var dy: u32 = 1u;
        var ly: u32 = ty - 1u;
        if (ty == 0u) { dy = 0u; ly = 7u; }
        else if (ty == 9u) { dy = 2u; ly = 0u; }

        var dz: u32 = 1u;
        var lz: u32 = tz - 1u;
        if (tz == 0u) { dz = 0u; lz = 7u; }
        else if (tz == 9u) { dz = 2u; lz = 0u; }

        let nb = brick_adj[adj_base + dz * 9u + dy * 3u + dx];
        if (nb != EMPTY_BRICK) {
            let src = nb * BRICK_VOL + local_idx(lx, ly, lz);
            tile_x[t] = x_in[src];
            tile_v[t] = active_vol[src];
            let nv = abs_normal[src];
            tile_nx[t] = nv.x;
            tile_ny[t] = nv.y;
            tile_nz[t] = nv.z;
        } else {
            tile_x[t] = 0.0;
            tile_v[t] = 0.0;
            tile_nx[t] = 0.0;
            tile_ny[t] = 0.0;
            tile_nz[t] = 0.0;
        }
        t = t + 64u;
    }

    workgroupBarrier();

    var k: u32 = tid;
    loop {
        if (k >= BRICK_VOL) {
            break;
        }
        let lx = k & 7u;
        let ly = (k >> 3u) & 7u;
        let lz = k >> 6u;
        let tx = lx + 1u;
        let ty = ly + 1u;
        let tz = lz + 1u;
        let ci = tile_idx(tx, ty, tz);
        let vc = tile_v[ci];
        let gi = bid * BRICK_VOL + k;

        var res: f32 = 0.0;
        if (vc > 0.0) {
            let xc = tile_x[ci];
            let ncx = tile_nx[ci];
            let ncy = tile_ny[ci];
            let ncz = tile_nz[ci];
            var acc: f32 = 0.0;

            let n0 = tile_idx(tx - 1u, ty, tz);
            if (tile_v[n0] > 0.0) { acc += face_cond(vc, ncx, tile_v[n0], tile_nx[n0]) * (xc - tile_x[n0]); }
            let n1 = tile_idx(tx + 1u, ty, tz);
            if (tile_v[n1] > 0.0) { acc += face_cond(vc, ncx, tile_v[n1], tile_nx[n1]) * (xc - tile_x[n1]); }

            let n2 = tile_idx(tx, ty - 1u, tz);
            if (tile_v[n2] > 0.0) { acc += face_cond(vc, ncy, tile_v[n2], tile_ny[n2]) * (xc - tile_x[n2]); }
            let n3 = tile_idx(tx, ty + 1u, tz);
            if (tile_v[n3] > 0.0) { acc += face_cond(vc, ncy, tile_v[n3], tile_ny[n3]) * (xc - tile_x[n3]); }

            let n4 = tile_idx(tx, ty, tz - 1u);
            if (tile_v[n4] > 0.0) { acc += face_cond(vc, ncz, tile_v[n4], tile_nz[n4]) * (xc - tile_x[n4]); }
            let n5 = tile_idx(tx, ty, tz + 1u);
            if (tile_v[n5] > 0.0) { acc += face_cond(vc, ncz, tile_v[n5], tile_nz[n5]) * (xc - tile_x[n5]); }

            res = acc * params.k_h + diag_bc[gi] * xc;
        }
        y_out[gi] = res;
        k = k + 64u;
    }
}
