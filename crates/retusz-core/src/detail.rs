//! Strip-based studio detail, multi-mode halo-free sharpening, texture, luminance-guided denoise,
//! and organic midtone 35 mm film grain (native 8-bit AND true 16-bit).
//!
//! Bounded RAM via 512-row strips with 16 px overlap padding (seamless strip stitching).
//! Author: Jack4B.

use crate::color::{box_filter, guided_filter};
use rayon::prelude::*;

const STRIP_ROWS: usize = 512;
const STRIP_PAD: usize = 16;

/// Separable 1D Gaussian blur on a 2D `f32` plane (`w * h`).
pub(crate) fn gaussian_blur_f32(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.15 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let r = (sigma * 3.0).ceil().max(1.0) as usize;
    let mut k = vec![0.0f32; 2 * r + 1];
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for i in 0..=2 * r {
        let d = i as f32 - r as f32;
        let v = (-d * d * inv2s2).exp();
        k[i] = v;
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }

    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, dst_row)| {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in k.iter().enumerate() {
                let xx = (x as isize + ki as isize - r as isize).clamp(0, w as isize - 1) as usize;
                acc += row[xx] * kv;
            }
            dst_row[x] = acc;
        }
    });

    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, dst_row)| {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in k.iter().enumerate() {
                let yy = (y as isize + ki as isize - r as isize).clamp(0, h as isize - 1) as usize;
                acc += tmp[yy * w + x] * kv;
            }
            dst_row[x] = acc;
        }
    });
    out
}

/// Fast morphological 5×5 min and max filters (separable horizontal + vertical passes).
fn morph_min_max_5x5(src: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mut h_min = vec![0.0f32; n];
    let mut h_max = vec![0.0f32; n];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let rmin = &mut h_min[y * w..(y + 1) * w];
        let rmax = &mut h_max[y * w..(y + 1) * w];
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(w - 1);
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for xx in x0..=x1 {
                let v = row[xx];
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
            rmin[x] = mn;
            rmax[x] = mx;
        }
    }
    let mut out_min = vec![0.0f32; n];
    let mut out_max = vec![0.0f32; n];
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(h - 1);
        for x in 0..w {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for yy in y0..=y1 {
                let vmin = h_min[yy * w + x];
                let vmax = h_max[yy * w + x];
                if vmin < mn { mn = vmin; }
                if vmax > mx { mx = vmax; }
            }
            out_min[y * w + x] = mn;
            out_max[y * w + x] = mx;
        }
    }
    (out_min, out_max)
}

fn self_guided_luma(y_ch: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let n = w * h;
    let m = box_filter(y_ch, w, h, r);
    let y2: Vec<f32> = y_ch.iter().map(|&v| v * v).collect();
    let m2 = box_filter(&y2, w, h, r);
    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for i in 0..n {
        let var = (m2[i] - m[i] * m[i]).max(0.0);
        let ai = var / (var + eps);
        a[i] = ai;
        b[i] = m[i] - ai * m[i];
    }
    let ma = box_filter(&a, w, h, r);
    let mb = box_filter(&b, w, h, r);
    (0..n).map(|i| ma[i] * y_ch[i] + mb[i]).collect()
}

fn denoise_strip_rgb255(rgb_f: &mut [f32], w: usize, h: usize, amount: f32) {
    let amt = amount.clamp(0.0, 1.0);
    if amt <= 1e-4 {
        return;
    }
    let n = w * h;
    let mut y_ch = vec![0.0f32; n];
    let mut y_norm = vec![0.0f32; n];
    let mut cr = vec![0.0f32; n];
    let mut cb = vec![0.0f32; n];
    for i in 0..n {
        let r = rgb_f[i * 3];
        let g = rgb_f[i * 3 + 1];
        let b = rgb_f[i * 3 + 2];
        let yv = 0.299 * r + 0.587 * g + 0.114 * b;
        y_ch[i] = yv;
        y_norm[i] = (yv / 255.0).clamp(0.0, 1.0);
        cr[i] = (r - yv) * 0.71326676 + 128.0;
        cb[i] = (b - yv) * 0.56433409 + 128.0;
    }

    let r_ch = (4.0 + 6.0 * amt).round().max(2.0) as usize;
    let eps_ch = 0.0025 + 0.0055 * (1.0 - amt);
    let mut cr_dn = guided_filter(&y_norm, &cr, w, h, r_ch, eps_ch);
    let mut cb_dn = guided_filter(&y_norm, &cb, w, h, r_ch, eps_ch);
    if amt > 0.55 {
        let r2 = (r_ch - 1).max(2);
        cr_dn = guided_filter(&y_norm, &cr_dn, w, h, r2, eps_ch * 0.85);
        cb_dn = guided_filter(&y_norm, &cb_dn, w, h, r2, eps_ch * 0.85);
    }

    let w_ch = (amt * 1.15).min(1.0);
    let eps_l = (5.0 + 13.0 * amt).powi(2);
    let l_dn = self_guided_luma(&y_ch, w, h, 2, eps_l);

    for i in 0..n {
        let cr_o = cr[i] + w_ch * (cr_dn[i] - cr[i]);
        let cb_o = cb[i] + w_ch * (cb_dn[i] - cb[i]);
        let w_luma = (0.38 * amt) * (1.0 - y_norm[i] * 0.50).clamp(0.25, 1.0);
        let y_o = y_ch[i] + w_luma * (l_dn[i] - y_ch[i]);
        let dc_r = cr_o - 128.0;
        let dc_b = cb_o - 128.0;
        rgb_f[i * 3] = (y_o + dc_r * 1.402).clamp(0.0, 255.0);
        rgb_f[i * 3 + 1] = (y_o - 0.71413629 * dc_r - 0.34413629 * dc_b).clamp(0.0, 255.0);
        rgb_f[i * 3 + 2] = (y_o + dc_b * 1.772).clamp(0.0, 255.0);
    }
}

fn rl_deconv_luma(y_ch: &[f32], w: usize, h: usize, amount: f32, sigma: f32, iters: usize) -> Vec<f32> {
    let n = w * h;
    let y_norm: Vec<f32> = y_ch.iter().map(|&v| (v / 255.0).clamp(1e-4, 1.0)).collect();
    let mut u = y_norm.clone();
    for _ in 0..iters {
        let u_blur = gaussian_blur_f32(&u, w, h, sigma);
        let ratio: Vec<f32> = y_norm
            .iter()
            .zip(u_blur.iter())
            .map(|(&yv, &ub)| (yv / ub.max(1e-4)).clamp(0.35, 2.8))
            .collect();
        let corr = gaussian_blur_f32(&ratio, w, h, sigma);
        for i in 0..n {
            u[i] = (u[i] * corr[i]).clamp(1e-4, 1.0);
        }
    }
    let (ymin, ymax) = morph_min_max_5x5(y_ch, w, h);
    let margin = (5.0 * amount).min(7.5);
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let d = (u[i] - y_norm[i]) * 255.0 * (1.55 * amount);
        out[i] = (y_ch[i] + d).clamp(ymin[i] - margin, ymax[i] + margin) - y_ch[i];
    }
    out
}

fn add_organic_grain(y_ch: &[f32], d_total: &mut [f32], w: usize, h: usize, y_offset: usize, grain: f32) {
    let amp = grain.clamp(0.0, 1.0) * 28.0;
    let n = w * h;
    let mut raw = vec![0.0f32; n];
    raw.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let yy = (y + y_offset) as u32;
        for (x, dst) in row.iter_mut().enumerate() {
            let xx = x as u32;
            let mut h1 = xx.wrapping_mul(374761393) ^ yy.wrapping_mul(668265263) ^ 0x9E3779B9;
            h1 = (h1 ^ (h1 >> 13)).wrapping_mul(1274126177);
            h1 ^= h1 >> 16;
            let mut h2 = xx.wrapping_mul(2246822519) ^ yy.wrapping_mul(3266489917) ^ 0x85EBCA6B;
            h2 = (h2 ^ (h2 >> 13)).wrapping_mul(668265263);
            h2 ^= h2 >> 16;
            *dst = (((h1 & 0xFFFF) + (h2 & 0xFFFF)) as f32) * (1.0 / 65535.0) - 1.0;
        }
    });
    let blurred = gaussian_blur_f32(&raw, w, h, 0.65);
    for i in 0..n {
        let l = (y_ch[i] * (1.0 / 255.0)).clamp(0.0, 1.0);
        if l <= 0.0 || l >= 1.0 {
            continue;
        }
        let w_m = 4.0 * l * (1.0 - l);
        let w_mid = w_m.powf(1.15);
        d_total[i] += blurred[i] * 1.45 * w_mid * amp;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_luma_delta(
    y_ch: &[f32],
    skin_strip: Option<&[f32]>,
    w: usize,
    h: usize,
    y_offset: usize,
    sharpen_amount: f32,
    sharpen_mode: &str,
    texture: f32,
    grain: f32,
) -> Vec<f32> {
    let n = w * h;
    let mut d_total = vec![0.0f32; n];

    if texture.abs() > 1e-4 {
        let y_fine = gaussian_blur_f32(y_ch, w, h, 0.7);
        let y_mid = gaussian_blur_f32(y_ch, w, h, 2.2);
        for i in 0..n {
            let mut dt = (y_fine[i] - y_mid[i]) * texture * 0.85;
            if texture > 0.0 {
                if let Some(sk) = skin_strip {
                    dt *= 1.0 - 0.55 * sk[i].clamp(0.0, 1.0);
                }
            }
            d_total[i] += dt;
        }
    }

    if sharpen_amount > 1e-4 {
        let amt = sharpen_amount.clamp(0.0, 1.0);
        match sharpen_mode {
            "soft" => {
                let y_sm = self_guided_luma(y_ch, w, h, 3, 24.0 * 24.0);
                for i in 0..n {
                    d_total[i] += -0.88 * amt * (y_ch[i] - y_sm[i]);
                }
            }
            "rl" => {
                let d_rl = rl_deconv_luma(y_ch, w, h, amt, 1.05, 3);
                for i in 0..n {
                    let prot = skin_strip.map(|s| 1.0 - 0.45 * s[i].clamp(0.0, 1.0)).unwrap_or(1.0);
                    d_total[i] += d_rl[i] * prot;
                }
            }
            mode => {
                let y_bl = gaussian_blur_f32(y_ch, w, h, 1.35);
                let (ymin, ymax) = morph_min_max_5x5(y_ch, w, h);
                let margin = (6.0 * amt).min(9.0);
                let is_portrait = mode != "edges";
                for i in 0..n {
                    let mut d_raw = (y_ch[i] - y_bl[i]) * (2.75 * amt);
                    if is_portrait {
                        if let Some(sk) = skin_strip {
                            d_raw *= 1.0 - 0.80 * sk[i].clamp(0.0, 1.0);
                        }
                    }
                    d_total[i] += (y_ch[i] + d_raw).clamp(ymin[i] - margin, ymax[i] + margin) - y_ch[i];
                }
            }
        }
    }

    if grain > 1e-4 {
        add_organic_grain(y_ch, &mut d_total, w, h, y_offset, grain);
    }

    d_total
}

/// Apply strip-based studio Detail pass (Denoise + Texture + 4-mode Sharpen + 35 mm Grain) on 8-bit RGB.
#[allow(clippy::too_many_arguments)]
pub fn apply_detail_u8(
    rgb8: &[u8],
    w: usize,
    h: usize,
    skin_mask: Option<&[f32]>,
    sharpen_amount: f32,
    sharpen_mode: &str,
    texture: f32,
    denoise: f32,
    grain: f32,
) -> Vec<u8> {
    if w == 0
        || h == 0
        || rgb8.len() != w * h * 3
        || (sharpen_amount <= 1e-4 && texture.abs() <= 1e-4 && denoise <= 1e-4 && grain <= 1e-4)
    {
        return rgb8.to_vec();
    }
    let mut out = vec![0u8; w * h * 3];
    let mut y0 = 0usize;
    while y0 < h {
        let y1 = (y0 + STRIP_ROWS).min(h);
        let sy0 = y0.saturating_sub(STRIP_PAD);
        let sy1 = (y1 + STRIP_PAD).min(h);
        let sh = sy1 - sy0;
        let sn = sh * w;

        let mut strip_f = vec![0.0f32; sn * 3];
        let src_slice = &rgb8[sy0 * w * 3..sy1 * w * 3];
        for i in 0..sn * 3 {
            strip_f[i] = src_slice[i] as f32;
        }
        if denoise > 1e-4 {
            denoise_strip_rgb255(&mut strip_f, w, sh, denoise);
        }

        let need_luma = sharpen_amount > 1e-4 || texture.abs() > 1e-4 || grain > 1e-4;
        let in0 = y0 - sy0;
        let in1 = y1 - sy0;
        if need_luma {
            let mut y_ch = vec![0.0f32; sn];
            for i in 0..sn {
                y_ch[i] = 0.2126 * strip_f[i * 3]
                    + 0.7152 * strip_f[i * 3 + 1]
                    + 0.0722 * strip_f[i * 3 + 2];
            }
            let sk_slice = skin_mask.map(|m| &m[sy0 * w..sy1 * w]);
            let delta = compute_luma_delta(
                &y_ch,
                sk_slice,
                w,
                sh,
                sy0,
                sharpen_amount,
                sharpen_mode,
                texture,
                grain,
            );
            for ly in in0..in1 {
                let oy = sy0 + ly;
                for x in 0..w {
                    let si = ly * w + x;
                    let oi = (oy * w + x) * 3;
                    let dv = delta[si];
                    out[oi] = (strip_f[si * 3] + dv + 0.5).clamp(0.0, 255.0) as u8;
                    out[oi + 1] = (strip_f[si * 3 + 1] + dv + 0.5).clamp(0.0, 255.0) as u8;
                    out[oi + 2] = (strip_f[si * 3 + 2] + dv + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        } else {
            for ly in in0..in1 {
                let oy = sy0 + ly;
                for x in 0..w {
                    let si = (ly * w + x) * 3;
                    let oi = (oy * w + x) * 3;
                    out[oi] = (strip_f[si] + 0.5).clamp(0.0, 255.0) as u8;
                    out[oi + 1] = (strip_f[si + 1] + 0.5).clamp(0.0, 255.0) as u8;
                    out[oi + 2] = (strip_f[si + 2] + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        }
        y0 = y1;
    }
    out
}

/// Apply strip-based studio Detail pass natively in true 16-bit (`u16` 0..65535, zero 8-bit quantization).
#[allow(clippy::too_many_arguments)]
pub fn apply_detail_u16(
    rgb16: &[u16],
    w: usize,
    h: usize,
    skin_mask: Option<&[f32]>,
    sharpen_amount: f32,
    sharpen_mode: &str,
    texture: f32,
    denoise: f32,
    grain: f32,
) -> Vec<u16> {
    if w == 0
        || h == 0
        || rgb16.len() != w * h * 3
        || (sharpen_amount <= 1e-4 && texture.abs() <= 1e-4 && denoise <= 1e-4 && grain <= 1e-4)
    {
        return rgb16.to_vec();
    }
    let to_255 = 255.0 / 65535.0f32;
    let from_255 = 65535.0 / 255.0f32;
    let mut out = vec![0u16; w * h * 3];
    let mut y0 = 0usize;
    while y0 < h {
        let y1 = (y0 + STRIP_ROWS).min(h);
        let sy0 = y0.saturating_sub(STRIP_PAD);
        let sy1 = (y1 + STRIP_PAD).min(h);
        let sh = sy1 - sy0;
        let sn = sh * w;

        let mut strip_f = vec![0.0f32; sn * 3];
        let src_slice = &rgb16[sy0 * w * 3..sy1 * w * 3];
        for i in 0..sn * 3 {
            strip_f[i] = src_slice[i] as f32 * to_255;
        }
        if denoise > 1e-4 {
            denoise_strip_rgb255(&mut strip_f, w, sh, denoise);
        }

        let need_luma = sharpen_amount > 1e-4 || texture.abs() > 1e-4 || grain > 1e-4;
        let in0 = y0 - sy0;
        let in1 = y1 - sy0;
        if need_luma {
            let mut y_ch = vec![0.0f32; sn];
            for i in 0..sn {
                y_ch[i] = 0.2126 * strip_f[i * 3]
                    + 0.7152 * strip_f[i * 3 + 1]
                    + 0.0722 * strip_f[i * 3 + 2];
            }
            let sk_slice = skin_mask.map(|m| &m[sy0 * w..sy1 * w]);
            let delta = compute_luma_delta(
                &y_ch,
                sk_slice,
                w,
                sh,
                sy0,
                sharpen_amount,
                sharpen_mode,
                texture,
                grain,
            );
            for ly in in0..in1 {
                let oy = sy0 + ly;
                for x in 0..w {
                    let si = ly * w + x;
                    let oi = (oy * w + x) * 3;
                    let dv = delta[si];
                    out[oi] = ((strip_f[si * 3] + dv) * from_255 + 0.5).clamp(0.0, 65535.0) as u16;
                    out[oi + 1] =
                        ((strip_f[si * 3 + 1] + dv) * from_255 + 0.5).clamp(0.0, 65535.0) as u16;
                    out[oi + 2] =
                        ((strip_f[si * 3 + 2] + dv) * from_255 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            }
        } else {
            for ly in in0..in1 {
                let oy = sy0 + ly;
                for x in 0..w {
                    let si = (ly * w + x) * 3;
                    let oi = (oy * w + x) * 3;
                    out[oi] = (strip_f[si] * from_255 + 0.5).clamp(0.0, 65535.0) as u16;
                    out[oi + 1] = (strip_f[si + 1] * from_255 + 0.5).clamp(0.0, 65535.0) as u16;
                    out[oi + 2] = (strip_f[si + 2] * from_255 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            }
        }
        y0 = y1;
    }
    out
}
