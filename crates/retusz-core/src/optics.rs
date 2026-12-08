//! Lens Optics & Lossless Geometric Transforms (`Optyka`):
//! - Lossless 90° rotation (`rotate_90`: 0..=3) and horizontal/vertical mirror (`flip_h`, `flip_v`).
//! - Brown–Conrady radial barrel/pincushion distortion (`lens_distortion`: `-0.5..=0.5`) with
//!   automatic edge-preserving zoom so black corners never appear.
//! - Lateral chromatic aberration correction (`lens_ca_red`, `lens_ca_blue`: `-1.0..=1.0`).
//! - High-contrast axial purple/green fringe defringing (`lens_defringe`: `0.0..=1.0`).
//! Identical math for 8-bit preview and true 16-bit export.
//! Author: Jack4B.

use crate::dnb::FaceBox;
use crate::params::Params;
use rayon::prelude::*;

pub fn has_orientation_change(params: &Params) -> bool {
    (params.rotate_90 % 4) != 0 || params.flip_h || params.flip_v
}

pub fn has_lens_optics(params: &Params) -> bool {
    params.lens_distortion.abs() > 1e-4
        || params.lens_ca_red.abs() > 1e-4
        || params.lens_ca_blue.abs() > 1e-4
        || params.lens_defringe > 1e-4
}

/// Lossless 90° clockwise rotation (`0..=3`) followed by horizontal/vertical flip on RGB buffers.
pub fn apply_orientation_rgb<T: Copy + Default + Send + Sync>(
    rgb: &[T],
    w: usize,
    h: usize,
    rotate_90: u8,
    flip_h: bool,
    flip_v: bool,
) -> (Vec<T>, usize, usize) {
    let r = rotate_90 % 4;
    if w == 0 || h == 0 || rgb.len() != w * h * 3 || (r == 0 && !flip_h && !flip_v) {
        return (rgb.to_vec(), w, h);
    }
    let (nw, nh) = if r == 1 || r == 3 { (h, w) } else { (w, h) };
    let mut out = vec![T::default(); nw * nh * 3];
    out.par_chunks_mut(nw * 3).enumerate().for_each(|(dy, dst_row)| {
        for dx in 0..nw {
            let fx = if flip_h { nw - 1 - dx } else { dx };
            let fy = if flip_v { nh - 1 - dy } else { dy };
            let (sx, sy) = match r {
                1 => (fy, h - 1 - fx),         // 90° CW
                2 => (w - 1 - fx, h - 1 - fy), // 180°
                3 => (w - 1 - fy, fx),         // 270° CW (90° CCW)
                _ => (fx, fy),
            };
            let si = (sy * w + sx) * 3;
            dst_row[dx * 3] = rgb[si];
            dst_row[dx * 3 + 1] = rgb[si + 1];
            dst_row[dx * 3 + 2] = rgb[si + 2];
        }
    });
    (out, nw, nh)
}

/// Lossless 90° rotation + flip for single-channel scalar maps (e.g. depth map).
pub fn apply_orientation_scalar(
    map: &[f32],
    w: usize,
    h: usize,
    rotate_90: u8,
    flip_h: bool,
    flip_v: bool,
) -> (Vec<f32>, usize, usize) {
    let r = rotate_90 % 4;
    if w == 0 || h == 0 || map.len() != w * h || (r == 0 && !flip_h && !flip_v) {
        return (map.to_vec(), w, h);
    }
    let (nw, nh) = if r == 1 || r == 3 { (h, w) } else { (w, h) };
    let mut out = vec![0.0f32; nw * nh];
    for dy in 0..nh {
        for dx in 0..nw {
            let fx = if flip_h { nw - 1 - dx } else { dx };
            let fy = if flip_v { nh - 1 - dy } else { dy };
            let (sx, sy) = match r {
                1 => (fy, h - 1 - fx),
                2 => (w - 1 - fx, h - 1 - fy),
                3 => (w - 1 - fy, fx),
                _ => (fx, fy),
            };
            out[dy * nw + dx] = map[sy * w + sx];
        }
    }
    (out, nw, nh)
}

/// Transform pixel-space face bounding boxes `[x, y, bw, bh]` through `rotate_90` + `flip_h`/`flip_v`.
pub fn transform_faces(
    faces: &[FaceBox],
    w: usize,
    h: usize,
    rotate_90: u8,
    flip_h: bool,
    flip_v: bool,
) -> Vec<FaceBox> {
    let r = rotate_90 % 4;
    if faces.is_empty() || (r == 0 && !flip_h && !flip_v) {
        return faces.to_vec();
    }
    let (wf, hf) = (w as f32, h as f32);
    let (nwf, nhf) = if r == 1 || r == 3 { (hf, wf) } else { (wf, hf) };
    faces
        .iter()
        .map(|&[x, y, bw, bh]| {
            let corners = [(x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh)];
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for (cx, cy) in corners {
                let (mut rx, mut ry) = match r {
                    1 => (hf - cy, cx),
                    2 => (wf - cx, hf - cy),
                    3 => (cy, wf - cx),
                    _ => (cx, cy),
                };
                if flip_h {
                    rx = nwf - rx;
                }
                if flip_v {
                    ry = nhf - ry;
                }
                min_x = min_x.min(rx);
                min_y = min_y.min(ry);
                max_x = max_x.max(rx);
                max_y = max_y.max(ry);
            }
            let ox = min_x.clamp(0.0, nwf);
            let oy = min_y.clamp(0.0, nhf);
            [ox, oy, (max_x - ox).max(1.0), (max_y - oy).max(1.0)]
        })
        .collect()
}

/// Transform 5-point facial landmarks through `rotate_90` + `flip_h`/`flip_v`.
pub fn transform_landmarks(
    lms: &[crate::skin_physics::Landmarks5],
    w: usize,
    h: usize,
    rotate_90: u8,
    flip_h: bool,
    flip_v: bool,
) -> Vec<crate::skin_physics::Landmarks5> {
    let r = rotate_90 % 4;
    if lms.is_empty() || (r == 0 && !flip_h && !flip_v) {
        return lms.to_vec();
    }
    let (wf, hf) = (w as f32, h as f32);
    let (nwf, nhf) = if r == 1 || r == 3 { (hf, wf) } else { (wf, hf) };
    lms.iter()
        .map(|pts| {
            let mut out = [[0.0f32; 2]; 5];
            for (i, &[cx, cy]) in pts.iter().enumerate() {
                let (mut rx, mut ry) = match r {
                    1 => (hf - cy, cx),
                    2 => (wf - cx, hf - cy),
                    3 => (cy, wf - cx),
                    _ => (cx, cy),
                };
                if flip_h {
                    rx = nwf - rx;
                }
                if flip_v {
                    ry = nhf - ry;
                }
                out[i] = [rx.clamp(0.0, nwf), ry.clamp(0.0, nhf)];
            }
            out
        })
        .collect()
}

#[inline]
fn sample_bilinear_ch_u8(src: &[u8], w: usize, h: usize, x: f32, y: f32, ch: usize) -> f32 {
    let cx = x.clamp(0.0, (w - 1) as f32);
    let cy = y.clamp(0.0, (h - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let v00 = src[(y0 * w + x0) * 3 + ch] as f32;
    let v10 = src[(y0 * w + x1) * 3 + ch] as f32;
    let v01 = src[(y1 * w + x0) * 3 + ch] as f32;
    let v11 = src[(y1 * w + x1) * 3 + ch] as f32;
    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

#[inline]
fn sample_bilinear_ch_u16(src: &[u16], w: usize, h: usize, x: f32, y: f32, ch: usize) -> f32 {
    let cx = x.clamp(0.0, (w - 1) as f32);
    let cy = y.clamp(0.0, (h - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let v00 = src[(y0 * w + x0) * 3 + ch] as f32;
    let v10 = src[(y0 * w + x1) * 3 + ch] as f32;
    let v01 = src[(y1 * w + x0) * 3 + ch] as f32;
    let v11 = src[(y1 * w + x1) * 3 + ch] as f32;
    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

/// Auto-zoom scale so Brown–Conrady radial warp + lateral CA never reveal out-of-frame borders.
#[inline]
fn auto_fill_scale(k1: f32, ca_r: f32, ca_b: f32) -> f32 {
    let ca_max = ca_r.abs().max(ca_b.abs());
    let mut scale = 1.0 + ca_max;
    if k1 > 0.0 {
        // Pincushion remap pulls source coordinates outward -> zoom in slightly so corners stay inside [0, 1]
        scale *= 1.0 / (1.0 + k1).max(0.5);
    } else if k1 < 0.0 {
        // Barrel remap pulls edge midpoints inward -> ensure corners remain covered
        scale *= 1.0 / (1.0 + 0.5 * k1).max(0.6);
    }
    scale
}

#[inline]
fn defringe_pixel(rgb: [f32; 3], luma_edge: f32, amount: f32) -> [f32; 3] {
    if amount <= 1e-4 || luma_edge < 0.06 {
        return rgb;
    }
    let [r, g, b] = rgb;
    let edge_w = ((luma_edge - 0.06) / 0.22).clamp(0.0, 1.0);
    // Purple / magenta fringe: R and B clearly above G along a high-contrast edge
    let purple = (r.min(b) - g).max(0.0);
    // Green axial fringe: G clearly above both R and B along a high-contrast edge
    let green = (g - r.max(b)).max(0.0);
    let strength = (amount * edge_w).clamp(0.0, 1.0);
    if purple > 0.03 {
        let w = (purple * 3.2 * strength).clamp(0.0, 0.92);
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        return [
            r + w * (luma - r),
            g + w * (luma - g),
            b + w * (luma - b),
        ];
    }
    if green > 0.035 {
        let w = (green * 2.8 * strength).clamp(0.0, 0.85);
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        return [
            r + w * (luma - r),
            g + w * (luma - g),
            b + w * (luma - b),
        ];
    }
    rgb
}

/// Apply Brown–Conrady radial distortion, lateral CA, and axial defringing to 8-bit RGB.
pub fn apply_lens_optics_u8(rgb8: &[u8], w: usize, h: usize, params: &Params) -> Vec<u8> {
    if w < 3 || h < 3 || rgb8.len() != w * h * 3 || !has_lens_optics(params) {
        return rgb8.to_vec();
    }
    let k1 = params.lens_distortion.clamp(-0.5, 0.5) * 0.45;
    let ca_r = params.lens_ca_red.clamp(-1.0, 1.0) * 0.012;
    let ca_b = params.lens_ca_blue.clamp(-1.0, 1.0) * 0.012;
    let do_warp = k1.abs() > 1e-5 || ca_r.abs() > 1e-5 || ca_b.abs() > 1e-5;

    let warped = if do_warp {
        let cx = (w as f32 - 1.0) * 0.5;
        let cy = (h as f32 - 1.0) * 0.5;
        let inv_r = 1.0 / cx.hypot(cy).max(1.0);
        let fill = auto_fill_scale(k1, ca_r, ca_b);
        let mut buf = vec![0u8; rgb8.len()];
        buf.par_chunks_mut(w * 3).enumerate().for_each(|(y, dst_row)| {
            let dy = (y as f32 - cy) * fill;
            for x in 0..w {
                let dx = (x as f32 - cx) * fill;
                let rn = (dx * dx + dy * dy).sqrt() * inv_r;
                let rad = 1.0 + k1 * rn * rn;
                let sx_g = cx + dx * rad;
                let sy_g = cy + dy * rad;
                let sx_r = cx + dx * rad * (1.0 + ca_r);
                let sy_r = cy + dy * rad * (1.0 + ca_r);
                let sx_b = cx + dx * rad * (1.0 + ca_b);
                let sy_b = cy + dy * rad * (1.0 + ca_b);

                let r = sample_bilinear_ch_u8(rgb8, w, h, sx_r, sy_r, 0);
                let g = sample_bilinear_ch_u8(rgb8, w, h, sx_g, sy_g, 1);
                let b = sample_bilinear_ch_u8(rgb8, w, h, sx_b, sy_b, 2);
                dst_row[x * 3] = (r + 0.5).clamp(0.0, 255.0) as u8;
                dst_row[x * 3 + 1] = (g + 0.5).clamp(0.0, 255.0) as u8;
                dst_row[x * 3 + 2] = (b + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
        buf
    } else {
        rgb8.to_vec()
    };

    if params.lens_defringe <= 1e-4 {
        return warped;
    }
    let def = params.lens_defringe.clamp(0.0, 1.0);
    let mut out = warped.clone();
    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, dst_row)| {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let lum = |xx: usize, yy: usize| -> f32 {
                let i = (yy * w + xx) * 3;
                (0.299 * warped[i] as f32
                    + 0.587 * warped[i + 1] as f32
                    + 0.114 * warped[i + 2] as f32)
                    / 255.0
            };
            let gx = (lum(xp, y) - lum(xm, y)).abs();
            let gy = (lum(x, yp) - lum(x, ym)).abs();
            let edge = gx.max(gy);
            let i = (y * w + x) * 3;
            let c = defringe_pixel(
                [
                    warped[i] as f32 / 255.0,
                    warped[i + 1] as f32 / 255.0,
                    warped[i + 2] as f32 / 255.0,
                ],
                edge,
                def,
            );
            dst_row[x * 3] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            dst_row[x * 3 + 1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            dst_row[x * 3 + 2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    });
    out
}

/// Apply Brown–Conrady radial distortion, lateral CA, and axial defringing to true 16-bit RGB.
pub fn apply_lens_optics_u16(rgb16: &[u16], w: usize, h: usize, params: &Params) -> Vec<u16> {
    if w < 3 || h < 3 || rgb16.len() != w * h * 3 || !has_lens_optics(params) {
        return rgb16.to_vec();
    }
    let k1 = params.lens_distortion.clamp(-0.5, 0.5) * 0.45;
    let ca_r = params.lens_ca_red.clamp(-1.0, 1.0) * 0.012;
    let ca_b = params.lens_ca_blue.clamp(-1.0, 1.0) * 0.012;
    let do_warp = k1.abs() > 1e-5 || ca_r.abs() > 1e-5 || ca_b.abs() > 1e-5;

    let warped = if do_warp {
        let cx = (w as f32 - 1.0) * 0.5;
        let cy = (h as f32 - 1.0) * 0.5;
        let inv_r = 1.0 / cx.hypot(cy).max(1.0);
        let fill = auto_fill_scale(k1, ca_r, ca_b);
        let mut buf = vec![0u16; rgb16.len()];
        buf.par_chunks_mut(w * 3).enumerate().for_each(|(y, dst_row)| {
            let dy = (y as f32 - cy) * fill;
            for x in 0..w {
                let dx = (x as f32 - cx) * fill;
                let rn = (dx * dx + dy * dy).sqrt() * inv_r;
                let rad = 1.0 + k1 * rn * rn;
                let sx_g = cx + dx * rad;
                let sy_g = cy + dy * rad;
                let sx_r = cx + dx * rad * (1.0 + ca_r);
                let sy_r = cy + dy * rad * (1.0 + ca_r);
                let sx_b = cx + dx * rad * (1.0 + ca_b);
                let sy_b = cy + dy * rad * (1.0 + ca_b);

                let r = sample_bilinear_ch_u16(rgb16, w, h, sx_r, sy_r, 0);
                let g = sample_bilinear_ch_u16(rgb16, w, h, sx_g, sy_g, 1);
                let b = sample_bilinear_ch_u16(rgb16, w, h, sx_b, sy_b, 2);
                dst_row[x * 3] = (r + 0.5).clamp(0.0, 65535.0) as u16;
                dst_row[x * 3 + 1] = (g + 0.5).clamp(0.0, 65535.0) as u16;
                dst_row[x * 3 + 2] = (b + 0.5).clamp(0.0, 65535.0) as u16;
            }
        });
        buf
    } else {
        rgb16.to_vec()
    };

    if params.lens_defringe <= 1e-4 {
        return warped;
    }
    let def = params.lens_defringe.clamp(0.0, 1.0);
    let inv65535 = 1.0 / 65535.0f32;
    let mut out = warped.clone();
    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, dst_row)| {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let lum = |xx: usize, yy: usize| -> f32 {
                let i = (yy * w + xx) * 3;
                (0.299 * warped[i] as f32
                    + 0.587 * warped[i + 1] as f32
                    + 0.114 * warped[i + 2] as f32)
                    * inv65535
            };
            let gx = (lum(xp, y) - lum(xm, y)).abs();
            let gy = (lum(x, yp) - lum(x, ym)).abs();
            let edge = gx.max(gy);
            let i = (y * w + x) * 3;
            let c = defringe_pixel(
                [
                    warped[i] as f32 * inv65535,
                    warped[i + 1] as f32 * inv65535,
                    warped[i + 2] as f32 * inv65535,
                ],
                edge,
                def,
            );
            dst_row[x * 3] = (c[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            dst_row[x * 3 + 1] = (c[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            dst_row[x * 3 + 2] = (c[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        }
    });
    out
}
