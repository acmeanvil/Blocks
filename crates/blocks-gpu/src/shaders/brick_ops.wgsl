// Shared WGSL compute kernels for Blocks M0:
// 1. `laplacian_7pt_brick`: 1 workgroup per active 8^3 brick cooperatively loads a 10^3 padded
//    halo tile via `brick_adj[bid][0..27]` into workgroup shared memory (`var<workgroup>`) and
//    evaluates the volume-weighted 7-point stencil with ZERO global hash lookups.
// 2. `dot_partial_brick`: Per-brick parallel tree reduction in workgroup shared memory emitting
//    1 `f32` partial sum per 512-voxel brick for exact CPU `f64` hybrid PCG accumulation.
// 3. `axpy_kernel`: `y[i] += alpha * x[i]`.

const EMPTY_BRICK: u32 = 0xFFFFFFFFu;
const BRICK_VOL: u32 = 512u;

struct LaplacianParams {
    num_bricks: u32,
    inv_h2: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> lap_params: LaplacianParams;
@group(0) @binding(1) var<storage, read> brick_adj: array<u32>;
@group(0) @binding(2) var<storage, read> vol_frac: array<f32>;
@group(0) @binding(3) var<storage, read> x_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;

var<workgroup> tile_x: array<f32, 1000>;
var<workgroup> tile_v: array<f32, 1000>;

fn tile_idx(tx: u32, ty: u32, tz: u32) -> u32 {
    return tx + 10u * (ty + 10u * tz);
}

fn local_idx(lx: u32, ly: u32, lz: u32) -> u32 {
    return lx + 8u * (ly + 8u * lz);
}

@compute @workgroup_size(64, 1, 1)
fn laplacian_7pt_brick(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let bid = wg_id.x;
    if (bid >= lap_params.num_bricks) {
        return;
    }

    let adj_base = bid * 27u;

    // Cooperatively load all 1000 cells of the 10x10x10 padded tile across 64 threads.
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
            let src_i = nb * BRICK_VOL + local_idx(lx, ly, lz);
            tile_x[t] = x_in[src_i];
            tile_v[t] = vol_frac[src_i];
        } else {
            tile_x[t] = 0.0;
            tile_v[t] = 0.0;
        }

        t = t + 64u;
    }

    workgroupBarrier();

    // Evaluate 512 interior voxels across 64 threads (8 voxels per thread) purely from shared memory.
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

        var res: f32 = 0.0;
        if (vc > 0.0) {
            let xc = tile_x[ci];
            var acc: f32 = 0.0;

            let n0 = tile_idx(tx - 1u, ty, tz);
            if (tile_v[n0] > 0.0) { acc += 0.5 * (vc + tile_v[n0]) * (xc - tile_x[n0]); }

            let n1 = tile_idx(tx + 1u, ty, tz);
            if (tile_v[n1] > 0.0) { acc += 0.5 * (vc + tile_v[n1]) * (xc - tile_x[n1]); }

            let n2 = tile_idx(tx, ty - 1u, tz);
            if (tile_v[n2] > 0.0) { acc += 0.5 * (vc + tile_v[n2]) * (xc - tile_x[n2]); }

            let n3 = tile_idx(tx, ty + 1u, tz);
            if (tile_v[n3] > 0.0) { acc += 0.5 * (vc + tile_v[n3]) * (xc - tile_x[n3]); }

            let n4 = tile_idx(tx, ty, tz - 1u);
            if (tile_v[n4] > 0.0) { acc += 0.5 * (vc + tile_v[n4]) * (xc - tile_x[n4]); }

            let n5 = tile_idx(tx, ty, tz + 1u);
            if (tile_v[n5] > 0.0) { acc += 0.5 * (vc + tile_v[n5]) * (xc - tile_x[n5]); }

            res = acc * lap_params.inv_h2;
        }
        y_out[bid * BRICK_VOL + k] = res;
        k = k + 64u;
    }
}

struct VecParams {
    len: u32,
    alpha: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> vec_params: VecParams;
@group(0) @binding(1) var<storage, read> vec_a: array<f32>;
@group(0) @binding(2) var<storage, read> vec_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> partials: array<f32>;

var<workgroup> reduce_buf: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn dot_partial_brick(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let base = wg_id.x * BRICK_VOL;
    var acc: f32 = 0.0;
    var k: u32 = tid;
    loop {
        if (k >= BRICK_VOL) {
            break;
        }
        let idx = base + k;
        if (idx < vec_params.len) {
            acc += vec_a[idx] * vec_b[idx];
        }
        k = k + 64u;
    }
    reduce_buf[tid] = acc;
    workgroupBarrier();

    // Tree reduction across 64 threads
    var stride: u32 = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            reduce_buf[tid] += reduce_buf[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        partials[wg_id.x] = reduce_buf[0];
    }
}

@group(0) @binding(0) var<uniform> axpy_params: VecParams;
@group(0) @binding(1) var<storage, read> axpy_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> axpy_y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn axpy_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < axpy_params.len) {
        axpy_y[idx] = axpy_y[idx] + axpy_params.alpha * axpy_x[idx];
    }
}
