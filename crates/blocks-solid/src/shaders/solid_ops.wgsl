// 8-color race-free matrix-free C3D8I (condensed incompatible-modes Q1) GPU operator
// with Dekker-Knuth double-float (`vec2<f32>` = hi + lo, ~48-bit mantissa / 14 decimal digits!)
// so Apple Silicon Metal (no hardware f64) matches CPU f64 even on slender bending beams!

struct SolidColorParams {
    color_offset: u32,
    color_count: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: SolidColorParams;
@group(0) @binding(1) var<storage, read> k_ref: array<vec2<f32>>;    // 24*24 double-float pairs
@group(0) @binding(2) var<storage, read> elem_nodes: array<u32>;     // 8 node IDs per element
@group(0) @binding(3) var<storage, read> elem_scale: array<f32>;     // element stiffness scale
@group(0) @binding(4) var<storage, read> u_in: array<vec2<f32>>;     // 3 * num_nodes (hi, lo)
@group(0) @binding(5) var<storage, read_write> f_out: array<vec2<f32>>; // 3 * num_nodes (hi, lo)

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let e = b - (s - a);
    return vec2<f32>(s, e);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = s.y + a.y + b.y;
    return quick_two_sum(s.x, t);
}

fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let e = fma(a, b, -p);
    return vec2<f32>(p, e);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, b.x);
    let t = p.y + a.x * b.y + a.y * b.x;
    return quick_two_sum(p.x, t);
}

@compute @workgroup_size(64, 1, 1)
fn solid_apply_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_e = gid.x;
    if (local_e >= params.color_count) {
        return;
    }
    let e = params.color_offset + local_e;
    let scale = vec2<f32>(elem_scale[e], 0.0);
    let n_base = e * 8u;

    var nodes: array<u32, 8>;
    var ue: array<vec2<f32>, 24>;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let nid = elem_nodes[n_base + i];
        nodes[i] = nid;
        let d = nid * 3u;
        ue[i * 3u] = u_in[d];
        ue[i * 3u + 1u] = u_in[d + 1u];
        ue[i * 3u + 2u] = u_in[d + 2u];
    }

    // Double-float matrix-vector product fe = scale * K_C3D8I * ue
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let r0 = (i * 3u) * 24u;
        let r1 = (i * 3u + 1u) * 24u;
        let r2 = (i * 3u + 2u) * 24u;
        var fx = vec2<f32>(0.0, 0.0);
        var fy = vec2<f32>(0.0, 0.0);
        var fz = vec2<f32>(0.0, 0.0);
        for (var j: u32 = 0u; j < 24u; j = j + 1u) {
            let uj = ue[j];
            fx = df_add(fx, df_mul(k_ref[r0 + j], uj));
            fy = df_add(fy, df_mul(k_ref[r1 + j], uj));
            fz = df_add(fz, df_mul(k_ref[r2 + j], uj));
        }
        let d = nodes[i] * 3u;
        f_out[d] = df_add(f_out[d], df_mul(scale, fx));
        f_out[d + 1u] = df_add(f_out[d + 1u], df_mul(scale, fy));
        f_out[d + 2u] = df_add(f_out[d + 2u], df_mul(scale, fz));
    }
}
