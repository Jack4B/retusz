// Retusz 1.0 GPU Compute Shader (WGSL):
// Dual 33^3 Tetrahedral 3D LUTs (`lut_bg` + `lut_sk`) mixed by bilinear quarter/full-res skin mask
// + Bilinear 3-channel spatial gain (`De-Shine`, `Mixed Light LED`, `Chromophore Even`, `Clarity`, `Plastyka 3D`, `bg_exposure`)
// + Per-channel soft-knee highlight protection + Vignette + AI Mask overlay (`M`) + Clipping zebra (`J`).
// Author: Jack4B.

struct Uniforms {
    width: u32,
    height: u32,
    lut_n: u32,
    show_clip: u32,
    show_mask: u32,
    mask_w: u32,
    mask_h: u32,
    gain_w: u32,
    gain_h: u32,
    vignette: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> lut_bg: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> lut_sk: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> skin_mask: array<f32>;
@group(0) @binding(5) var<storage, read> gain_rgb: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> dst_rgba: array<u32>;

fn lut_bg_at(ir: u32, ig: u32, ib: u32) -> vec3<f32> {
    let n = u.lut_n;
    return lut_bg[(ir * n + ig) * n + ib].xyz;
}

fn lut_sk_at(ir: u32, ig: u32, ib: u32) -> vec3<f32> {
    let n = u.lut_n;
    return lut_sk[(ir * n + ig) * n + ib].xyz;
}

fn sample_tetra_bg(rgb01: vec3<f32>) -> vec3<f32> {
    let nm1 = f32(u.lut_n - 1u);
    let x = clamp(rgb01, vec3<f32>(0.0), vec3<f32>(1.0)) * nm1;
    let max_i = u.lut_n - 2u;
    let r0 = min(u32(floor(x.x)), max_i);
    let g0 = min(u32(floor(x.y)), max_i);
    let b0 = min(u32(floor(x.z)), max_i);
    let fr = x.x - f32(r0);
    let fg = x.y - f32(g0);
    let fb = x.z - f32(b0);

    let v000 = lut_bg_at(r0, g0, b0);
    let v111 = lut_bg_at(r0 + 1u, g0 + 1u, b0 + 1u);

    if (fr >= fg) {
        if (fg >= fb) {
            let va = lut_bg_at(r0 + 1u, g0, b0);
            let vb = lut_bg_at(r0 + 1u, g0 + 1u, b0);
            return (1.0 - fr) * v000 + (fr - fg) * va + (fg - fb) * vb + fb * v111;
        } else if (fr >= fb) {
            let va = lut_bg_at(r0 + 1u, g0, b0);
            let vb = lut_bg_at(r0 + 1u, g0, b0 + 1u);
            return (1.0 - fr) * v000 + (fr - fb) * va + (fb - fg) * vb + fg * v111;
        } else {
            let va = lut_bg_at(r0, g0, b0 + 1u);
            let vb = lut_bg_at(r0 + 1u, g0, b0 + 1u);
            return (1.0 - fb) * v000 + (fb - fr) * va + (fr - fg) * vb + fg * v111;
        }
    } else {
        if (fb > fg) {
            let va = lut_bg_at(r0, g0, b0 + 1u);
            let vb = lut_bg_at(r0, g0 + 1u, b0 + 1u);
            return (1.0 - fb) * v000 + (fb - fg) * va + (fg - fr) * vb + fr * v111;
        } else if (fb > fr) {
            let va = lut_bg_at(r0, g0 + 1u, b0);
            let vb = lut_bg_at(r0, g0 + 1u, b0 + 1u);
            return (1.0 - fg) * v000 + (fg - fb) * va + (fb - fr) * vb + fr * v111;
        } else {
            let va = lut_bg_at(r0, g0 + 1u, b0);
            let vb = lut_bg_at(r0 + 1u, g0 + 1u, b0);
            return (1.0 - fg) * v000 + (fg - fr) * va + (fr - fb) * vb + fb * v111;
        }
    }
}

fn sample_tetra_sk(rgb01: vec3<f32>) -> vec3<f32> {
    let nm1 = f32(u.lut_n - 1u);
    let x = clamp(rgb01, vec3<f32>(0.0), vec3<f32>(1.0)) * nm1;
    let max_i = u.lut_n - 2u;
    let r0 = min(u32(floor(x.x)), max_i);
    let g0 = min(u32(floor(x.y)), max_i);
    let b0 = min(u32(floor(x.z)), max_i);
    let fr = x.x - f32(r0);
    let fg = x.y - f32(g0);
    let fb = x.z - f32(b0);

    let v000 = lut_sk_at(r0, g0, b0);
    let v111 = lut_sk_at(r0 + 1u, g0 + 1u, b0 + 1u);

    if (fr >= fg) {
        if (fg >= fb) {
            let va = lut_sk_at(r0 + 1u, g0, b0);
            let vb = lut_sk_at(r0 + 1u, g0 + 1u, b0);
            return (1.0 - fr) * v000 + (fr - fg) * va + (fg - fb) * vb + fb * v111;
        } else if (fr >= fb) {
            let va = lut_sk_at(r0 + 1u, g0, b0);
            let vb = lut_sk_at(r0 + 1u, g0, b0 + 1u);
            return (1.0 - fr) * v000 + (fr - fb) * va + (fb - fg) * vb + fg * v111;
        } else {
            let va = lut_sk_at(r0, g0, b0 + 1u);
            let vb = lut_sk_at(r0 + 1u, g0, b0 + 1u);
            return (1.0 - fb) * v000 + (fb - fr) * va + (fr - fg) * vb + fg * v111;
        }
    } else {
        if (fb > fg) {
            let va = lut_sk_at(r0, g0, b0 + 1u);
            let vb = lut_sk_at(r0, g0 + 1u, b0 + 1u);
            return (1.0 - fb) * v000 + (fb - fg) * va + (fg - fr) * vb + fr * v111;
        } else if (fb > fr) {
            let va = lut_sk_at(r0, g0 + 1u, b0);
            let vb = lut_sk_at(r0, g0 + 1u, b0 + 1u);
            return (1.0 - fg) * v000 + (fg - fb) * va + (fb - fr) * vb + fr * v111;
        } else {
            let va = lut_sk_at(r0, g0 + 1u, b0);
            let vb = lut_sk_at(r0 + 1u, g0 + 1u, b0);
            return (1.0 - fg) * v000 + (fg - fr) * va + (fr - fb) * vb + fb * v111;
        }
    }
}

fn sample_mask_bilinear(x: u32, y: u32) -> f32 {
    if (u.mask_w == 0u || u.mask_h == 0u) {
        return 0.0;
    }
    if (u.mask_w == u.width && u.mask_h == u.height) {
        return clamp(skin_mask[y * u.mask_w + x], 0.0, 1.0);
    }
    let fx = clamp((f32(x) + 0.5) * (f32(u.mask_w) / f32(max(u.width, 1u))) - 0.5, 0.0, f32(u.mask_w - 1u));
    let fy = clamp((f32(y) + 0.5) * (f32(u.mask_h) / f32(max(u.height, 1u))) - 0.5, 0.0, f32(u.mask_h - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.mask_w - 1u);
    let y1 = min(y0 + 1u, u.mask_h - 1u);
    let wx = fx - f32(x0);
    let wy = fy - f32(y0);
    let v00 = skin_mask[y0 * u.mask_w + x0];
    let v10 = skin_mask[y0 * u.mask_w + x1];
    let v01 = skin_mask[y1 * u.mask_w + x0];
    let v11 = skin_mask[y1 * u.mask_w + x1];
    return clamp((v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy, 0.0, 1.0);
}

fn sample_gain3_bilinear(x: u32, y: u32) -> vec3<f32> {
    if (u.gain_w == 0u || u.gain_h == 0u) {
        return vec3<f32>(0.0);
    }
    if (u.gain_w == u.width && u.gain_h == u.height) {
        return gain_rgb[y * u.gain_w + x].xyz;
    }
    let fx = clamp((f32(x) + 0.5) * (f32(u.gain_w) / f32(max(u.width, 1u))) - 0.5, 0.0, f32(u.gain_w - 1u));
    let fy = clamp((f32(y) + 0.5) * (f32(u.gain_h) / f32(max(u.height, 1u))) - 0.5, 0.0, f32(u.gain_h - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, u.gain_w - 1u);
    let y1 = min(y0 + 1u, u.gain_h - 1u);
    let wx = fx - f32(x0);
    let wy = fy - f32(y0);
    let v00 = gain_rgb[y0 * u.gain_w + x0].xyz;
    let v10 = gain_rgb[y0 * u.gain_w + x1].xyz;
    let v01 = gain_rgb[y1 * u.gain_w + x0].xyz;
    let v11 = gain_rgb[y1 * u.gain_w + x1].xyz;
    return (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy;
}

fn apply_gain_soft_knee(acc: f32, g: f32) -> f32 {
    let v_lin = acc * g;
    if (g <= 1.0 || v_lin <= 0.72) {
        return clamp(v_lin, 0.0, 1.0);
    }
    let k = max(0.72, acc);
    let d = v_lin - k;
    let h = max(1.0 - k, 0.0);
    return clamp(k + (d * h) / (d + h + 1e-6), 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= u.width || y >= u.height) {
        return;
    }
    let idx = y * u.width + x;
    let packed = src_rgba[idx];
    let r8 = f32(packed & 0xFFu) / 255.0;
    let g8 = f32((packed >> 8u) & 0xFFu) / 255.0;
    let b8 = f32((packed >> 16u) & 0xFFu) / 255.0;
    let rgb01 = vec3<f32>(r8, g8, b8);

    let sk = sample_mask_bilinear(x, y);
    var c: vec3<f32>;
    if (sk <= 1e-4) {
        c = sample_tetra_bg(rgb01);
    } else if (sk >= 0.9999) {
        c = sample_tetra_sk(rgb01);
    } else {
        let cb = sample_tetra_bg(rgb01);
        let cs = sample_tetra_sk(rgb01);
        c = mix(cb, cs, sk);
    }

    var vig_mul = 1.0;
    if (abs(u.vignette) > 1e-4) {
        let nx = (f32(x) / f32(max(u.width, 1u))) - 0.5;
        let ny = (f32(y) / f32(max(u.height, 1u))) - 0.5;
        let r2 = 2.2 * (nx * nx + ny * ny);
        vig_mul = clamp(1.0 + 0.55 * u.vignette * r2 * r2, 0.25, 1.75);
    }

    let g3 = (vec3<f32>(1.0) + sample_gain3_bilinear(x, y)) * vig_mul;
    if (abs(g3.x - 1.0) > 1e-4) { c.x = apply_gain_soft_knee(c.x, g3.x); }
    if (abs(g3.y - 1.0) > 1e-4) { c.y = apply_gain_soft_knee(c.y, g3.y); }
    if (abs(g3.z - 1.0) > 1e-4) { c.z = apply_gain_soft_knee(c.z, g3.z); }

    let raw_r = u32(clamp(c.x, 0.0, 1.0) * 255.0 + 0.5);
    let raw_g = u32(clamp(c.y, 0.0, 1.0) * 255.0 + 0.5);
    let raw_b = u32(clamp(c.z, 0.0, 1.0) * 255.0 + 0.5);

    if (u.show_mask != 0u && sk > 0.02) {
        let ov_a = 0.42 * sk;
        c = mix(c, vec3<f32>(0.94, 0.22, 0.30), ov_a);
    }

    var ro = u32(clamp(c.x, 0.0, 1.0) * 255.0 + 0.5);
    var go = u32(clamp(c.y, 0.0, 1.0) * 255.0 + 0.5);
    var bo = u32(clamp(c.z, 0.0, 1.0) * 255.0 + 0.5);

    if (u.show_clip != 0u) {
        if (raw_r >= 254u || raw_g >= 254u || raw_b >= 254u) {
            ro = 245u; go = 55u; bo = 55u;
        } else if (raw_r <= 1u && raw_g <= 1u && raw_b <= 1u) {
            ro = 55u; go = 135u; bo = 250u;
        }
    }

    dst_rgba[idx] = ro | (go << 8u) | (bo << 16u) | (255u << 24u);
}
