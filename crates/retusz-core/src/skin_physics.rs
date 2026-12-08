//! Biophysical skin optics, Dual-Illuminant Mixed-Light solver, Two-Band Blemish Auto-Heal,
//! Anatomical Under-Eye & Eyes/Teeth enhancement, Frequency-Separated Healing Brush (`Q`),
//! and Fast Local Laplacian Filter (Fast LLF) in Rust (`retusz-core`).
//!
//! References:
//! - Tsumura et al., SIGGRAPH 2003 (Beer-Lambert hemoglobin/melanin optical density).
//! - Mallick et al., CVPR 2005 / Yang et al., ECCV 2010 (Dichromatic SUV specular removal).
//! - Hsu, Mertens, Paris & Durand, SIGGRAPH 2008 (Spatially-varying dual-illuminant mixed light).
//! - Aubry, Paris, Hasinoff, Kautz, Durand, ACM TOG 2014 (Fast Local Laplacian Filters).
//!
//! Author: Jack4B.

use crate::color::{guided_refine_rgb, lab_to_rgb01, lin_to_srgb, rgb01_to_lab, srgb_to_lin};
use crate::detail::gaussian_blur_f32;
use crate::dnb::FaceBox;
use crate::params::HealStroke;
use crate::tone::{lin_to_oklab, oklab_to_lin_gamut};

pub const FACE_WORK_PX: f32 = 256.0;

/// 5-point facial landmarks `[right_eye, left_eye, nose, right_mouth, left_mouth]` in pixel coordinates.
pub type Landmarks5 = [[f32; 2]; 5];

/// Decompose an sRGB 0..1 skin pixel into Beer-Lambert optical density Melanin and Hemoglobin components
/// (`-log10(I_lin)` domain, Tsumura et al. SIGGRAPH 2003). Returns `(melanin, hemoglobin)`.
#[inline]
pub fn decompose_chromophores(srgb: [f32; 3]) -> (f32, f32) {
    let lin = srgb_to_lin(srgb);
    let dr = -lin[0].max(1e-4).log10();
    let dg = -lin[1].max(1e-4).log10();
    let db = -lin[2].max(1e-4).log10();
    let hemoglobin = (dg - dr) - 0.35 * (db - dg);
    let melanin = 0.65 * (db - dr) + 0.35 * dr;
    (melanin, hemoglobin)
}

/// Dichromatic SUV De-Shine (Mallick 2005 / Yang 2010) on a single RGB pixel `[0..255]`.
#[inline]
pub fn deshine_pixel_rgb(rgb: [f32; 3], base_diffuse: [f32; 3], amount: f32) -> [f32; 3] {
    let amt = amount.clamp(0.0, 1.0);
    if amt <= 1e-4 {
        return rgb;
    }
    let i_min = rgb[0].min(rgb[1]).min(rgb[2]);
    let base_min = base_diffuse[0].min(base_diffuse[1]).min(base_diffuse[2]);
    let lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    let base_lum = 0.299 * base_diffuse[0] + 0.587 * base_diffuse[1] + 0.114 * base_diffuse[2];

    let spec_min = (i_min - base_min).max(0.0);
    let spec_lum = (lum - base_lum).max(0.0);
    let spec = spec_min.min(1.15 * spec_lum);
    let glare_w = (spec / 28.0).clamp(0.0, 1.0);

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let base_c = base_diffuse[c] - base_lum;
        let cur_c = rgb[c] - lum;
        out[c] = (rgb[c] - amt * 0.96 * spec + amt * 0.55 * glare_w * (base_c - cur_c)).clamp(0.0, 255.0);
    }
    out
}

/// Fast Local Laplacian Filter remapping function `r_gamma(L)` (Aubry et al. 2014).
#[inline]
pub fn fast_llf_remap(l: f32, gamma: f32, alpha: f32, sigma_r: f32) -> f32 {
    let d = l - gamma;
    let w = (-(d * d) / (2.0 * sigma_r * sigma_r)).exp();
    (l + alpha * d * w).clamp(0.0, 100.0)
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    vals[vals.len() / 2]
}

fn resize_plane_bilinear(src: &[f32], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    if w == nw && h == nh {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; nw * nh];
    let sx = w as f32 / nw.max(1) as f32;
    let sy = h as f32 / nh.max(1) as f32;
    for y in 0..nh {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let wy = fy - y0 as f32;
        for x in 0..nw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let wx = fx - x0 as f32;
            let v00 = src[y0 * w + x0];
            let v10 = src[y0 * w + x1];
            let v01 = src[y1 * w + x0];
            let v11 = src[y1 * w + x1];
            out[y * nw + x] =
                (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy;
        }
    }
    out
}

fn resize_rgb_f32(src: &[f32], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    if w == nw && h == nh {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; nw * nh * 3];
    let sx = w as f32 / nw.max(1) as f32;
    let sy = h as f32 / nh.max(1) as f32;
    for y in 0..nh {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let wy = fy - y0 as f32;
        for x in 0..nw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let wx = fx - x0 as f32;
            let oi = (y * nw + x) * 3;
            for c in 0..3 {
                let v00 = src[(y0 * w + x0) * 3 + c];
                let v10 = src[(y0 * w + x1) * 3 + c];
                let v01 = src[(y1 * w + x0) * 3 + c];
                let v11 = src[(y1 * w + x1) * 3 + c];
                out[oi + c] =
                    (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy;
            }
        }
    }
    out
}

/// Fast large-sigma Gaussian blur via downsampling when `sigma > 6`.
fn fast_gauss_plane(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 6.0 || w.min(h) <= 16 {
        return gaussian_blur_f32(src, w, h, sigma);
    }
    let sc = (5.0 / sigma).min(1.0);
    let sw = ((w as f32 * sc).round() as usize).max(8);
    let sh = ((h as f32 * sc).round() as usize).max(8);
    if sw >= w || sh >= h {
        return gaussian_blur_f32(src, w, h, sigma);
    }
    let sm = resize_plane_bilinear(src, w, h, sw, sh);
    let bl = gaussian_blur_f32(&sm, sw, sh, sigma * (sw as f32 / w as f32));
    resize_plane_bilinear(&bl, sw, sh, w, h)
}

/// Dichromatic SUV Specular Highlight Removal (`Redukcja połysku / De-Shine`).
/// Returns per-channel multiplicative gain `(w * h * 3)` in `-0.45..+0.25`.
pub fn deshine_gain(rgb8: &[u8], w: usize, h: usize, mask: &[f32], amount: f32) -> Vec<f32> {
    let n = w * h;
    let amt = amount.clamp(0.0, 1.0);
    if amt <= 1e-4 || n == 0 || rgb8.len() < n * 3 || mask.len() < n {
        return vec![0.0f32; n * 3];
    }
    let mut i_min = vec![0.0f32; n];
    let mut lum = vec![0.0f32; n];
    let mut chroma = vec![0.0f32; n];
    let mut sk_mins = Vec::new();
    let mut sk_lums = Vec::new();
    for i in 0..n {
        let r = rgb8[i * 3] as f32;
        let g = rgb8[i * 3 + 1] as f32;
        let b = rgb8[i * 3 + 2] as f32;
        let mn = r.min(g).min(b);
        let mx = r.max(g).max(b);
        let lv = 0.299 * r + 0.587 * g + 0.114 * b;
        i_min[i] = mn;
        lum[i] = lv;
        chroma[i] = (mx - mn).max(1.0);
        if mask[i] > 0.25 {
            sk_mins.push(mn);
            sk_lums.push(lv);
        }
    }
    if sk_mins.len() < 25 {
        return vec![0.0f32; n * 3];
    }
    let med_min = median_f32(&mut sk_mins);
    let med_lum = median_f32(&mut sk_lums);

    let mut w_diff = vec![0.0f32; n];
    let mut wr = vec![0.0f32; n];
    let mut wg = vec![0.0f32; n];
    let mut wb = vec![0.0f32; n];
    for i in 0..n {
        let m = mask[i].clamp(0.0, 1.0);
        let sat_r = (chroma[i] / i_min[i].max(10.0) / 0.35).clamp(0.02, 1.0);
        let dm = (i_min[i] - med_min).max(0.0);
        let dl = (lum[i] - med_lum).max(0.0);
        let wm = (-(dm * dm) / (2.0 * 11.0 * 11.0)).exp();
        let wl = (-(dl * dl) / (2.0 * 14.0 * 14.0)).exp();
        let wd = m * sat_r * wm * wl + 1e-4 * m;
        w_diff[i] = wd;
        wr[i] = rgb8[i * 3] as f32 * wd;
        wg[i] = rgb8[i * 3 + 1] as f32 * wd;
        wb[i] = rgb8[i * 3 + 2] as f32 * wd;
    }

    let sigma = (w.min(h) as f32 / 4.0).max(6.0);
    let den = fast_gauss_plane(&w_diff, w, h, sigma);
    let br = fast_gauss_plane(&wr, w, h, sigma);
    let bg = fast_gauss_plane(&wg, w, h, sigma);
    let bb = fast_gauss_plane(&wb, w, h, sigma);

    let mut spec = vec![0.0f32; n];
    let mut base_rgb = vec![[0.0f32; 3]; n];
    let mut base_lum = vec![0.0f32; n];
    for i in 0..n {
        let d = den[i] + 1e-6;
        let b0 = br[i] / d;
        let b1 = bg[i] / d;
        let b2 = bb[i] / d;
        base_rgb[i] = [b0, b1, b2];
        let bmin = b0.min(b1).min(b2);
        let bl = 0.299 * b0 + 0.587 * b1 + 0.114 * b2;
        base_lum[i] = bl;
        let sm = (i_min[i] - bmin).max(0.0);
        let sl = (lum[i] - bl).max(0.0);
        spec[i] = sm.min(1.15 * sl);
    }

    let spec_low = fast_gauss_plane(&spec, w, h, (w.min(h) as f32 / 48.0).max(1.2));
    let mut gain = vec![0.0f32; n * 3];
    for i in 0..n {
        let m = mask[i].clamp(0.0, 1.0);
        if m <= 1e-4 {
            continue;
        }
        let glare_w = (spec_low[i] / 28.0).clamp(0.0, 1.0) * m;
        for c in 0..3 {
            let cur = rgb8[i * 3 + c] as f32;
            let base_c = base_rgb[i][c] - base_lum[i];
            let cur_c = cur - lum[i];
            let target = (cur - amt * 0.96 * spec_low[i] + amt * 0.55 * glare_w * (base_c - cur_c))
                .clamp(0.0, 255.0);
            let g = if cur > 4.0 { target / cur - 1.0 } else { 0.0 };
            gain[i * 3 + c] = (g * m).clamp(-0.45, 0.25);
        }
    }
    gain
}

/// Biophysical skin evening combining Beer-Lambert hemoglobin balancing (Tsumura 2003)
/// with low-frequency CIELAB a*/b* evening. Returns `(w * h * 3)` per-channel gain in `-0.35..+0.35`.
pub fn chromophore_even_gain(
    rgb8: &[u8],
    w: usize,
    h: usize,
    mask: &[f32],
    faces: &[FaceBox],
    amount: f32,
) -> Vec<f32> {
    let n = w * h;
    let amt = amount.clamp(0.0, 1.0);
    if amt <= 1e-4 || n == 0 || rgb8.len() < n * 3 || mask.len() < n {
        return vec![0.0f32; n * 3];
    }
    let m_bin: Vec<f32> = mask.iter().map(|&v| if v > 0.3 { 1.0 } else { 0.0 }).collect();
    let m_sum: f32 = m_bin.iter().sum();
    if m_sum < 50.0 {
        return vec![0.0f32; n * 3];
    }
    let mut fws: Vec<f32> = faces.iter().map(|f| f[2]).collect();
    let fw = if fws.is_empty() { w as f32 / 3.0 } else { median_f32(&mut fws) };

    let mut hem = vec![0.0f32; n];
    let mut od = vec![[0.0f32; 3]; n];
    let mut lab_a = vec![0.0f32; n];
    let mut lab_b = vec![0.0f32; n];
    let mut hem_sk = Vec::new();
    let mut a_sk = Vec::new();
    let mut b_sk = Vec::new();

    for i in 0..n {
        let srgb = [
            rgb8[i * 3] as f32 / 255.0,
            rgb8[i * 3 + 1] as f32 / 255.0,
            rgb8[i * 3 + 2] as f32 / 255.0,
        ];
        let lin = srgb_to_lin(srgb);
        let dr = -lin[0].max(1e-4).log10();
        let dg = -lin[1].max(1e-4).log10();
        let db = -lin[2].max(1e-4).log10();
        od[i] = [dr, dg, db];
        let hv = (dg - dr) - 0.35 * (db - dg);
        hem[i] = hv;
        let lab = rgb01_to_lab(srgb);
        lab_a[i] = lab[1];
        lab_b[i] = lab[2];
        if mask[i] > 0.5 {
            hem_sk.push(hv);
            a_sk.push(lab[1]);
            b_sk.push(lab[2]);
        }
    }
    let hem_med = if hem_sk.len() > 20 {
        median_f32(&mut hem_sk)
    } else {
        hem.iter().zip(m_bin.iter()).map(|(&a, &b)| a * b).sum::<f32>() / m_sum.max(1.0)
    };
    let a_targ = if a_sk.len() > 20 {
        median_f32(&mut a_sk)
    } else {
        lab_a.iter().zip(m_bin.iter()).map(|(&a, &b)| a * b).sum::<f32>() / m_sum.max(1.0)
    };
    let b_targ = if b_sk.len() > 20 {
        median_f32(&mut b_sk)
    } else {
        lab_b.iter().zip(m_bin.iter()).map(|(&a, &b)| a * b).sum::<f32>() / m_sum.max(1.0)
    };

    let sig_h = (fw / 42.0).max(1.2);
    let hem_m: Vec<f32> = hem.iter().zip(m_bin.iter()).map(|(&a, &b)| a * b).collect();
    let hem_num = fast_gauss_plane(&hem_m, w, h, sig_h);
    let m_den_h = fast_gauss_plane(&m_bin, w, h, sig_h);

    let sig_ab = (fw * 0.5).max(3.0);
    let a_m: Vec<f32> = lab_a.iter().zip(m_bin.iter()).map(|(&a, &b)| a * b).collect();
    let b_m: Vec<f32> = lab_b.iter().zip(m_bin.iter()).map(|(&a, &b)| a * b).collect();
    let a_num = fast_gauss_plane(&a_m, w, h, sig_ab);
    let b_num = fast_gauss_plane(&b_m, w, h, sig_ab);
    let m_den_ab = fast_gauss_plane(&m_bin, w, h, sig_ab);

    let mut gain = vec![0.0f32; n * 3];
    for i in 0..n {
        let m = mask[i].clamp(0.0, 1.0);
        if m <= 1e-4 {
            continue;
        }
        let hem_low = hem_num[i] / (m_den_h[i] + 1e-4);
        let d_hem = (hem_low - hem_med).clamp(-0.18, 0.18) * amt * m;
        let d0 = (od[i][0] - 0.10 * d_hem).clamp(0.0, 4.0);
        let d1 = (od[i][1] - 0.78 * d_hem).clamp(0.0, 4.0);
        let d2 = (od[i][2] - 0.56 * d_hem).clamp(0.0, 4.0);
        let lin_c = [10.0_f32.powf(-d0), 10.0_f32.powf(-d1), 10.0_f32.powf(-d2)];
        let srgb_hem = lin_to_srgb([
            lin_c[0].clamp(0.0, 1.0),
            lin_c[1].clamp(0.0, 1.0),
            lin_c[2].clamp(0.0, 1.0),
        ]);
        let mut lab_t = rgb01_to_lab(srgb_hem);
        let a_low = a_num[i] / (m_den_ab[i] + 1e-4);
        let b_low = b_num[i] / (m_den_ab[i] + 1e-4);
        let mut ca = a_targ - a_low;
        let mut cb = b_targ - b_low;
        let mag = ca.hypot(cb);
        let sc = (12.0 / (mag + 1e-6)).min(1.0);
        ca *= sc;
        cb *= sc;
        lab_t[1] += 0.65 * amt * ca * m;
        lab_t[2] += 0.65 * amt * cb * m;
        let rgb_t = lab_to_rgb01(lab_t);
        for c in 0..3 {
            let cur = rgb8[i * 3 + c] as f32 / 255.0;
            let g = if cur > 0.03 { rgb_t[c] / cur - 1.0 } else { 0.0 };
            gain[i * 3 + c] = (g * m).clamp(-0.35, 0.35);
        }
    }
    gain
}

/// Anatomical face + neck skin mask resilient to extreme split LED lighting.
pub fn mixed_light_face_mask(
    rgb8: &[u8],
    w: usize,
    h: usize,
    mask: &[f32],
    faces: &[FaceBox],
    lms: Option<&[Landmarks5]>,
) -> Vec<f32> {
    let n = w * h;
    let mut m_base = vec![0.0f32; n];
    for i in 0..n.min(mask.len()) {
        m_base[i] = mask[i].clamp(0.0, 1.0);
    }
    if faces.is_empty() || n == 0 {
        return m_base;
    }

    let mut y_eff = vec![0.0f32; n];
    for i in 0..n {
        let r = rgb8[i * 3] as f32;
        let g = rgb8[i * 3 + 1] as f32;
        let b = rgb8[i * 3 + 2] as f32;
        y_eff[i] = (0.299 * r + 0.587 * g + 0.114 * b).max(0.58 * r + 0.30 * g + 0.12 * b);
    }

    let mut anat = vec![0.0f32; n];
    let mut feat = vec![0.0f32; n];
    for (idx, &[fx, fy, fw, fh]) in faces.iter().enumerate() {
        let cx = fx + 0.5 * fw;
        let cy = fy + 0.52 * fh;
        let rx_e = (fw * 0.48).max(1.0);
        let ry_e = (fh * 0.58).max(1.0);
        let rx_n = (fw * 0.28).max(1.0);
        let ry_n = (fh * 0.26).max(1.0);
        let cy_n = fy + 1.05 * fh;

        let rx_c = (fw * 0.36).max(1.0);
        let ry_c = (fh * 0.40).max(1.0);
        let mut core_y = Vec::new();
        let x0 = ((cx - rx_e.max(rx_n)).floor() as isize).max(0) as usize;
        let x1 = ((cx + rx_e.max(rx_n)).ceil() as isize).min(w as isize) as usize;
        let y0 = ((cy - ry_e).floor() as isize).max(0) as usize;
        let y1 = ((cy_n + ry_n).ceil() as isize).min(h as isize) as usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let dcx = (x as f32 - cx) / rx_c;
                let dcy = (y as f32 - cy) / ry_c;
                if dcx * dcx + dcy * dcy <= 1.0 {
                    core_y.push(y_eff[y * w + x]);
                }
            }
        }
        let (y_lo, y_hi) = if core_y.len() >= 16 {
            core_y.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p22 = core_y[(core_y.len() * 22) / 100];
            let mut clean: Vec<f32> = core_y.iter().copied().filter(|&v| v >= p22).collect();
            if clean.len() < 10 {
                clean = core_y;
            }
            let y_med = median_f32(&mut clean);
            ((y_med * 0.40).max(16.0), (y_med * 1.48).max(248.0).min(255.0))
        } else {
            (0.0, 255.0)
        };

        for y in y0..y1 {
            for x in x0..x1 {
                let dx1 = (x as f32 - cx) / rx_e;
                let dy1 = (y as f32 - cy) / ry_e;
                let dx2 = (x as f32 - cx) / rx_n;
                let dy2 = (y as f32 - cy_n) / ry_n;
                if dx1 * dx1 + dy1 * dy1 <= 1.0 || dx2 * dx2 + dy2 * dy2 <= 1.0 {
                    let i = y * w + x;
                    if y_eff[i] >= y_lo && y_eff[i] <= y_hi {
                        anat[i] = 1.0;
                    }
                }
            }
        }

        if let Some(pts) = lms.and_then(|l| l.get(idx)) {
            let erx = (fw * 0.12).max(1.0);
            let ery = (fh * 0.08).max(1.0);
            for ep in [pts[0], pts[1]] {
                let ex0 = ((ep[0] - erx).floor() as isize).max(0) as usize;
                let ex1 = ((ep[0] + erx).ceil() as isize).min(w as isize) as usize;
                let ey0 = ((ep[1] - ery).floor() as isize).max(0) as usize;
                let ey1 = ((ep[1] + ery).ceil() as isize).min(h as isize) as usize;
                for y in ey0..ey1 {
                    for x in ex0..ex1 {
                        let dx = (x as f32 - ep[0]) / erx;
                        let dy = (y as f32 - ep[1]) / ery;
                        if dx * dx + dy * dy <= 1.0 {
                            feat[y * w + x] = feat[y * w + x].max(0.9);
                        }
                    }
                }
            }
            let mcx = 0.5 * (pts[3][0] + pts[4][0]);
            let mcy = 0.5 * (pts[3][1] + pts[4][1]);
            let mrx = ((pts[4][0] - pts[3][0]).abs() * 0.55).max(fw * 0.14).max(1.0);
            let mry = (fh * 0.065).max(1.0);
            let mx0 = ((mcx - mrx).floor() as isize).max(0) as usize;
            let mx1 = ((mcx + mrx).ceil() as isize).min(w as isize) as usize;
            let my0 = ((mcy - mry).floor() as isize).max(0) as usize;
            let my1 = ((mcy + mry).ceil() as isize).min(h as isize) as usize;
            for y in my0..my1 {
                for x in mx0..mx1 {
                    let dx = (x as f32 - mcx) / mrx;
                    let dy = (y as f32 - mcy) / mry;
                    if dx * dx + dy * dy <= 1.0 {
                        feat[y * w + x] = feat[y * w + x].max(0.75);
                    }
                }
            }
        }
    }

    if feat.iter().any(|&v| v > 0.0) {
        let feat_bl = gaussian_blur_f32(&feat, w, h, (w.max(h) as f32 * 0.008).max(1.0));
        for i in 0..n {
            anat[i] *= 1.0 - feat_bl[i].clamp(0.0, 0.9);
        }
    }
    let anat_bl = gaussian_blur_f32(&anat, w, h, (w.max(h) as f32 * 0.012).max(1.0));
    let mut y_guide = vec![0.0f32; n * 3];
    for i in 0..n {
        let g = (y_eff[i] / 255.0).clamp(0.0, 1.0);
        y_guide[i * 3] = g;
        y_guide[i * 3 + 1] = g;
        y_guide[i * 3 + 2] = g;
    }
    let r_ref = ((w.max(h) as f32 * 0.012) as usize).max(2);
    let anat_ref = guided_refine_rgb(&y_guide, &anat_bl, w, h, r_ref, 3e-3);
    (0..n).map(|i| m_base[i].max(anat_ref[i]).clamp(0.0, 1.0)).collect()
}

/// Dual-Illuminant Spatially-Varying Mixed-Light Portrait Solver (`Światło mieszane LED`).
/// Unifies split-lit faces (e.g. half white flash, half magenta/red club LED) in tight skin ROI.
/// Returns `(w * h * 3)` per-channel gain in `-0.68..+1.05`.
pub fn mixed_light_gain(
    rgb8: &[u8],
    w: usize,
    h: usize,
    mask: &[f32],
    faces: &[FaceBox],
    lms: Option<&[Landmarks5]>,
    amount: f32,
) -> Vec<f32> {
    let n = w * h;
    let amt = amount.clamp(0.0, 1.0);
    if amt <= 1e-4 || n == 0 || rgb8.len() < n * 3 {
        return vec![0.0f32; n * 3];
    }
    let m = mixed_light_face_mask(rgb8, w, h, mask, faces, lms);

    // Find tight bounding box of active skin mask
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
    let mut active = 0usize;
    for y in 0..h {
        for x in 0..w {
            if m[y * w + x] > 0.02 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                active += 1;
            }
        }
    }
    if active < 25 {
        return vec![0.0f32; n * 3];
    }

    let mut fws: Vec<f32> = faces.iter().map(|f| f[2]).collect();
    let fw = if fws.is_empty() { w as f32 / 3.0 } else { median_f32(&mut fws) };
    let pad = (fw * 0.25).round().max(12.0) as usize;
    let x0 = min_x.saturating_sub(pad);
    let y0 = min_y.saturating_sub(pad);
    let x1 = (max_x + pad + 1).min(w);
    let y1 = (max_y + pad + 1).min(h);
    let rw = x1 - x0;
    let rh = y1 - y0;
    let rn = rw * rh;

    let mut m_roi = vec![0.0f32; rn];
    let mut l_r = vec![0.0f32; rn];
    let mut a_r = vec![0.0f32; rn];
    let mut b_r = vec![0.0f32; rn];
    let mut cur_r = vec![[0.0f32; 3]; rn];
    let mut sk_ls = Vec::new();

    let h_canon = 52.0f32.to_radians();
    let c_canon = 0.064f32;
    let a_canon = c_canon * h_canon.cos();
    let b_canon = c_canon * h_canon.sin();
    let (mut w_sum, mut a_acc, mut b_acc, mut m_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    for ry in 0..rh {
        for rx in 0..rw {
            let ri = ry * rw + rx;
            let fi = (y0 + ry) * w + (x0 + rx);
            let mv = m[fi];
            m_roi[ri] = mv;
            m_sum += mv as f64;
            let srgb = [
                rgb8[fi * 3] as f32 / 255.0,
                rgb8[fi * 3 + 1] as f32 / 255.0,
                rgb8[fi * 3 + 2] as f32 / 255.0,
            ];
            cur_r[ri] = srgb;
            let ok = lin_to_oklab(srgb_to_lin(srgb));
            l_r[ri] = ok[0];
            a_r[ri] = ok[1];
            b_r[ri] = ok[2];
            if mv > 0.30 {
                sk_ls.push(ok[0]);
            }
            let c = ok[1].hypot(ok[2]);
            let h_ang = ok[2].atan2(ok[1]);
            let dh = (h_ang - h_canon).sin().atan2((h_ang - h_canon).cos());
            let wh = mv
                * (-(dh * dh) / (2.0 * 0.32 * 0.32)).exp()
                * (-((c - c_canon).powi(2)) / (2.0 * 0.026 * 0.026)).exp()
                * ((ok[0] - 0.35) / 0.20).clamp(0.0, 1.0);
            w_sum += wh as f64;
            a_acc += (wh * ok[1]) as f64;
            b_acc += (wh * ok[2]) as f64;
        }
    }
    if sk_ls.len() < 25 {
        return vec![0.0f32; n * 3];
    }
    let f_healthy = (w_sum / (m_sum + 1e-5)) as f32;
    let (a_h, b_h) = if w_sum > 1.0 {
        ((a_acc / w_sum) as f32, (b_acc / w_sum) as f32)
    } else {
        (a_canon, b_canon)
    };
    let beta = (1.0 - 1.5 * f_healthy).clamp(0.32, 1.0);
    let a_target = (1.0 - beta) * a_h + beta * a_canon;
    let b_target = (1.0 - beta) * b_h + beta * b_canon;
    let l_med = median_f32(&mut sk_ls).clamp(0.56, 0.78);

    let sig1 = (fw / 18.0).max(1.2);
    let sig2 = (fw / 6.0).max(2.5);
    let den1 = fast_gauss_plane(&m_roi, rw, rh, sig1);
    let den2 = fast_gauss_plane(&m_roi, rw, rh, sig2);

    let low_field = |arr: &[f32]| -> Vec<f32> {
        let weighted: Vec<f32> = arr.iter().zip(m_roi.iter()).map(|(&v, &mv)| v * mv).collect();
        let f1 = fast_gauss_plane(&weighted, rw, rh, sig1);
        let f2 = fast_gauss_plane(&weighted, rw, rh, sig2);
        (0..rn)
            .map(|i| 0.72 * (f1[i] / (den1[i] + 1e-4)) + 0.28 * (f2[i] / (den2[i] + 1e-4)))
            .collect()
    };

    let l_low = low_field(&l_r);
    let a_low = low_field(&a_r);
    let b_low = low_field(&b_r);

    let mut g_full = vec![0.0f32; n * 3];
    for ry in 0..rh {
        for rx in 0..rw {
            let ri = ry * rw + rx;
            let mv = m_roi[ri];
            if mv <= 1e-4 {
                continue;
            }
            let a_new = a_r[ri] + amt * mv * (a_target - a_low[ri]) - (0.65 * amt) * mv * (a_r[ri] - a_low[ri]);
            let b_new = b_r[ri] + amt * mv * (b_target - b_low[ri]) - (0.65 * amt) * mv * (b_r[ri] - b_low[ri]);
            let l_new = (l_r[ri] + (0.58 * amt) * mv * (l_med - l_low[ri]).clamp(-0.22, 0.22)).clamp(0.0, 1.0);
            let rgb_t = lin_to_srgb(oklab_to_lin_gamut([l_new, a_new, b_new]));
            let fi = ((y0 + ry) * w + (x0 + rx)) * 3;
            for c in 0..3 {
                let cur = cur_r[ri][c];
                let g = if cur > 0.02 { rgb_t[c] / cur - 1.0 } else { 0.0 };
                g_full[fi + c] = (g * mv).clamp(-0.68, 1.05);
            }
        }
    }
    g_full
}

fn default_landmarks_for_face(f: FaceBox) -> Landmarks5 {
    let [fx, fy, fw, fh] = f;
    [
        [fx + 0.31 * fw, fy + 0.38 * fh],
        [fx + 0.69 * fw, fy + 0.38 * fh],
        [fx + 0.50 * fw, fy + 0.58 * fh],
        [fx + 0.35 * fw, fy + 0.76 * fh],
        [fx + 0.65 * fw, fy + 0.76 * fh],
    ]
}

fn fill_rot_ellipse(buf: &mut [f32], w: usize, h: usize, cx: f32, cy: f32, rx: f32, ry: f32, ang_rad: f32, val: f32) {
    let rx = rx.max(1.0);
    let ry = ry.max(1.0);
    let rad = rx.max(ry);
    let x0 = ((cx - rad).floor() as isize).max(0) as usize;
    let x1 = ((cx + rad).ceil() as isize).min(w as isize) as usize;
    let y0 = ((cy - rad).floor() as isize).max(0) as usize;
    let y1 = ((cy + rad).ceil() as isize).min(h as isize) as usize;
    let (ca, sa) = (ang_rad.cos(), ang_rad.sin());
    for y in y0..y1 {
        for x in x0..x1 {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let ux = (dx * ca + dy * sa) / rx;
            let uy = (-dx * sa + dy * ca) / ry;
            if ux * ux + uy * uy <= 1.0 {
                buf[y * w + x] = buf[y * w + x].max(val);
            }
        }
    }
}

fn safe_skin_weights_work(work_rgb: &[f32], mask_w: &[f32], lms_w: &Landmarks5, w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut feat = vec![0.0f32; n];
    let e0 = lms_w[0];
    let e1 = lms_w[1];
    let d = (e1[0] - e0[0]).hypot(e1[1] - e0[1]).max(1.0);
    let ang = (e1[1] - e0[1]).atan2(e1[0] - e0[0]);
    fill_rot_ellipse(&mut feat, w, h, e0[0], e0[1], 0.30 * d, 0.17 * d, ang, 1.0);
    fill_rot_ellipse(&mut feat, w, h, e1[0], e1[1], 0.30 * d, 0.17 * d, ang, 1.0);
    fill_rot_ellipse(&mut feat, w, h, lms_w[2][0], lms_w[2][1], 0.14 * d, 0.09 * d, ang, 1.0);
    let mcx = 0.5 * (lms_w[3][0] + lms_w[4][0]);
    let mcy = 0.5 * (lms_w[3][1] + lms_w[4][1]);
    let mw = (lms_w[4][0] - lms_w[3][0]).hypot(lms_w[4][1] - lms_w[3][1]).max(0.55 * d);
    fill_rot_ellipse(&mut feat, w, h, mcx, mcy, 0.72 * mw, 0.28 * mw, ang, 1.0);

    let mut l_vals = vec![0.0f32; n];
    let mut sk_l = Vec::new();
    for i in 0..n {
        let lv = rgb01_to_lab([
            work_rgb[i * 3] / 255.0,
            work_rgb[i * 3 + 1] / 255.0,
            work_rgb[i * 3 + 2] / 255.0,
        ])[0];
        l_vals[i] = lv;
        if mask_w[i] > 0.4 {
            sk_l.push(lv);
        }
    }
    if sk_l.len() > 40 {
        let med_l = median_f32(&mut sk_l);
        for i in 0..n {
            if l_vals[i] < med_l - 32.0 {
                feat[i] = 1.0;
            }
        }
    }
    let feat_f = gaussian_blur_f32(&feat, w, h, 2.2);
    (0..n).map(|i| (mask_w[i].clamp(0.0, 1.0) * (1.0 - feat_f[i])).clamp(0.0, 1.0)).collect()
}

fn heal_blemishes_work(work_rgb: &[f32], safe_w: &[f32], w: usize, h: usize, amount: f32) -> Vec<f32> {
    let n = w * h;
    if amount <= 1e-4 {
        return vec![0.0f32; n * 3];
    }
    let mut ch = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for i in 0..n {
        ch[0][i] = work_rgb[i * 3];
        ch[1][i] = work_rgb[i * 3 + 1];
        ch[2][i] = work_rgb[i * 3 + 2];
    }
    let sm = [
        gaussian_blur_f32(&ch[0], w, h, 1.2),
        gaussian_blur_f32(&ch[1], w, h, 1.2),
        gaussian_blur_f32(&ch[2], w, h, 1.2),
    ];
    let base = [
        gaussian_blur_f32(&sm[0], w, h, 6.5),
        gaussian_blur_f32(&sm[1], w, h, 6.5),
        gaussian_blur_f32(&sm[2], w, h, 6.5),
    ];

    let mut score = vec![0.0f32; n];
    let mut sk_scores = Vec::new();
    for i in 0..n {
        let dr = base[0][i] - sm[0][i];
        let dg = base[1][i] - sm[1][i];
        let db = base[2][i] - sm[2][i];
        let sc = 0.55 * dg + 0.30 * db + 0.15 * dr + 0.35 * (dg - 0.7 * dr).max(0.0);
        score[i] = sc;
        if safe_w[i] > 0.35 {
            sk_scores.push(sc);
        }
    }
    if sk_scores.len() < 60 {
        return vec![0.0f32; n * 3];
    }
    let med = median_f32(&mut sk_scores);
    let mut abs_dev: Vec<f32> = sk_scores.iter().map(|&v| (v - med).abs()).collect();
    let mad = median_f32(&mut abs_dev) * 1.4826 + 0.8;
    let thr = (med + 2.2 * mad).max(3.2);
    let denom = (1.8 * mad).max(4.0);

    let mut raw_b = vec![0.0f32; n];
    let mut max_rb = 0.0f32;
    for i in 0..n {
        let v = ((score[i] - thr) / denom).clamp(0.0, 1.0) * safe_w[i].clamp(0.0, 1.0);
        raw_b[i] = v;
        max_rb = max_rb.max(v);
    }
    if max_rb < 0.05 {
        return vec![0.0f32; n * 3];
    }

    // 5×5 elliptic dilation + smooth feather
    let mut dil = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let mut mx = 0.0f32;
            for dy in -2isize..=2 {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -2isize..=2 {
                    if dx * dx + dy * dy <= 5 {
                        let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                        mx = mx.max(raw_b[yy * w + xx]);
                    }
                }
            }
            dil[y * w + x] = mx;
        }
    }
    let bl = gaussian_blur_f32(&dil, w, h, 1.6);
    let b_mask: Vec<f32> = (0..n)
        .map(|i| (bl[i] * 1.35).clamp(0.0, 1.0) * safe_w[i].clamp(0.0, 1.0))
        .collect();

    let w_clean: Vec<f32> = (0..n)
        .map(|i| (1.0 - b_mask[i] * 0.95).clamp(0.02, 1.0) * (safe_w[i] + 0.05))
        .collect();
    let den = gaussian_blur_f32(&w_clean, w, h, 5.5);
    let mut healed = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for c in 0..3 {
        let num_in: Vec<f32> = (0..n).map(|i| sm[c][i] * w_clean[i]).collect();
        let num = gaussian_blur_f32(&num_in, w, h, 5.5);
        for i in 0..n {
            healed[c][i] = num[i] / (den[i] + 1e-5);
        }
    }

    let amt = amount.clamp(0.0, 1.0);
    let mut delta = vec![0.0f32; n * 3];
    for i in 0..n {
        let w_b = amt * b_mask[i];
        if w_b > 1e-5 {
            delta[i * 3] = w_b * (healed[0][i] - sm[0][i]);
            delta[i * 3 + 1] = w_b * (healed[1][i] - sm[1][i]);
            delta[i * 3 + 2] = w_b * (healed[2][i] - sm[2][i]);
        }
    }
    delta
}

fn soften_under_eye_work(work_rgb: &[f32], lms_w: &Landmarks5, w: usize, h: usize, amount: f32) -> Vec<f32> {
    let n = w * h;
    let amt = amount.clamp(0.0, 1.0);
    if amt <= 1e-4 {
        return vec![0.0f32; n * 3];
    }
    let p_re = lms_w[0];
    let p_le = lms_w[1];
    let p_nose = lms_w[2];
    let d = (p_le[0] - p_re[0]).hypot(p_le[1] - p_re[1]);
    if d < 12.0 {
        return vec![0.0f32; n * 3];
    }
    let ex = [(p_le[0] - p_re[0]) / d, (p_le[1] - p_re[1]) / d];
    let mut ey = [-ex[1], ex[0]];
    let mid = [0.5 * (p_re[0] + p_le[0]), 0.5 * (p_re[1] + p_le[1])];
    if ey[0] * (p_nose[0] - mid[0]) + ey[1] * (p_nose[1] - mid[1]) < 0.0 {
        ey = [-ey[0], -ey[1]];
    }

    let mut ch = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for i in 0..n {
        ch[0][i] = work_rgb[i * 3];
        ch[1][i] = work_rgb[i * 3 + 1];
        ch[2][i] = work_rgb[i * 3 + 2];
    }
    let sm = [
        gaussian_blur_f32(&ch[0], w, h, 2.4),
        gaussian_blur_f32(&ch[1], w, h, 2.4),
        gaussian_blur_f32(&ch[2], w, h, 2.4),
    ];
    let lum_sm: Vec<f32> = (0..n)
        .map(|i| 0.299 * sm[0][i] + 0.587 * sm[1][i] + 0.114 * sm[2][i])
        .collect();

    let mut delta = vec![0.0f32; n * 3];
    for ep in [p_re, p_le] {
        let mut ck_r = Vec::new();
        let mut ck_g = Vec::new();
        let mut ck_b = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - ep[0];
                let dy = y as f32 - ep[1];
                let u = (dx * ex[0] + dy * ex[1]) / d;
                let v = (dx * ey[0] + dy * ey[1]) / d;
                let i = y * w + x;
                if u.abs() <= 0.26 && (0.55..=0.85).contains(&v) && lum_sm[i] > 35.0 {
                    ck_r.push(sm[0][i]);
                    ck_g.push(sm[1][i]);
                    ck_b.push(sm[2][i]);
                }
            }
        }
        if ck_r.len() < 12 {
            continue;
        }
        let cheek = [
            median_f32(&mut ck_r),
            median_f32(&mut ck_g),
            median_f32(&mut ck_b),
        ];
        let cheek_lum = 0.299 * cheek[0] + 0.587 * cheek[1] + 0.114 * cheek[2];

        let mut step_c = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
        let mut guard_v = vec![0.0f32; n];
        let mut max_cres = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - ep[0];
                let dy = y as f32 - ep[1];
                let u = (dx * ex[0] + dy * ex[1]) / d;
                let v = (dx * ey[0] + dy * ey[1]) / d;
                let v_arc = v - 0.08 * (u / 0.34).powi(2);
                let w_eye_guard = ((v_arc - 0.135) / 0.055).clamp(0.0, 1.0);
                let i = y * w + x;
                guard_v[i] = w_eye_guard;
                if w_eye_guard <= 1e-4 {
                    continue;
                }
                let w_u = (-0.5 * (u / 0.24).powi(2)).exp();
                let w_v = (-0.5 * ((v_arc - 0.275) / 0.082).powi(2)).exp();
                let w_low = ((0.50 - v_arc) / 0.08).clamp(0.0, 1.0);
                let w_nd = ((lum_sm[i] - (cheek_lum - 68.0).max(24.0)) / 24.0).clamp(0.0, 1.0);
                let w_cres = w_u * w_v * w_eye_guard * w_low * w_nd;
                max_cres = max_cres.max(w_cres);
                if w_cres > 1e-4 {
                    let lum_def = (cheek_lum - lum_sm[i]).max(0.0);
                    let w_dark = (lum_def / 14.0).clamp(0.15, 1.0);
                    let k = amt * 0.72 * w_cres * w_dark;
                    for c in 0..3 {
                        step_c[c][i] = k * (cheek[c] - sm[c][i]).clamp(-6.0, 42.0);
                    }
                }
            }
        }
        if max_cres < 0.02 {
            continue;
        }
        for c in 0..3 {
            let bl = gaussian_blur_f32(&step_c[c], w, h, 1.8);
            for i in 0..n {
                delta[i * 3 + c] += bl[i] * guard_v[i];
            }
        }
    }
    delta
}

fn enhance_eyes_teeth_work(work_rgb: &[f32], lms_w: &Landmarks5, w: usize, h: usize, amount: f32) -> Vec<f32> {
    let n = w * h;
    let amt = amount.clamp(0.0, 1.0);
    if amt <= 1e-4 {
        return vec![0.0f32; n * 3];
    }
    let (p_re, p_le, _, p_rm, p_lm) = (lms_w[0], lms_w[1], lms_w[2], lms_w[3], lms_w[4]);
    let d_eye = (p_le[0] - p_re[0]).hypot(p_le[1] - p_re[1]);
    if d_eye < 12.0 {
        return vec![0.0f32; n * 3];
    }
    let r_eye = 0.175 * d_eye;

    let mut ch = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for i in 0..n {
        ch[0][i] = work_rgb[i * 3];
        ch[1][i] = work_rgb[i * 3 + 1];
        ch[2][i] = work_rgb[i * 3 + 2];
    }
    let sm = [
        gaussian_blur_f32(&ch[0], w, h, 1.6),
        gaussian_blur_f32(&ch[1], w, h, 1.6),
        gaussian_blur_f32(&ch[2], w, h, 1.6),
    ];

    let mut delta = vec![0.0f32; n * 3];

    let mc_x = 0.5 * (p_rm[0] + p_lm[0]);
    let mc_y = 0.5 * (p_rm[1] + p_lm[1]);
    let mw = (p_lm[0] - p_rm[0]).hypot(p_lm[1] - p_rm[1]).max(0.55 * d_eye);
    let ang = (p_lm[1] - p_rm[1]).atan2(p_lm[0] - p_rm[0]);
    let (ca, sa) = (ang.cos(), ang.sin());

    for y in 0..h {
        let yf = y as f32;
        for x in 0..w {
            let xf = x as f32;
            let i = y * w + x;
            let (r, g, b) = (ch[0][i], ch[1][i], ch[2][i]);
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;

            for ep in [p_re, p_le] {
                let dist = (xf - ep[0]).hypot(yf - ep[1]);
                if dist < 1.8 * r_eye {
                    let w_iris = (-((dist - 0.52 * r_eye) / (0.26 * r_eye)).powi(4)).exp();
                    let w_tone = ((lum - 24.0) / 22.0).clamp(0.0, 1.0) * ((235.0 - lum) / 25.0).clamp(0.0, 1.0);
                    let wi = w_iris * w_tone;
                    if wi > 1e-4 {
                        delta[i * 3] += amt * wi * (0.75 * (r - sm[0][i]) + 0.12 * r);
                        delta[i * 3 + 1] += amt * wi * (0.75 * (g - sm[1][i]) + 0.12 * g);
                        delta[i * 3 + 2] += amt * wi * (0.75 * (b - sm[2][i]) + 0.12 * b);
                    }
                    let r_alm = ((xf - ep[0]) / (1.35 * r_eye)).hypot((yf - ep[1]) / (0.68 * r_eye));
                    let w_sc = (1.0 - (r_alm - 0.75).max(0.0) / 0.35).clamp(0.0, 1.0)
                        * ((dist - 0.72 * r_eye) / (0.20 * r_eye)).clamp(0.0, 1.0)
                        * ((lum - 90.0) / 40.0).clamp(0.0, 1.0);
                    if w_sc > 1e-4 {
                        let red_ex = (r - 0.5 * (g + b)).max(0.0);
                        delta[i * 3] -= amt * 0.35 * w_sc * red_ex;
                        delta[i * 3 + 1] += amt * 0.15 * w_sc * red_ex + amt * 3.5 * w_sc;
                        delta[i * 3 + 2] += amt * 0.20 * w_sc * red_ex + amt * 4.0 * w_sc;
                    }
                }
            }

            let ux = ((xf - mc_x) * ca + (yf - mc_y) * sa) / (0.58 * mw);
            let uy = (-(xf - mc_x) * sa + (yf - mc_y) * ca) / (0.28 * mw);
            let r2 = ux * ux + uy * uy;
            if r2 < 3.5 {
                let w_mouth = (-(r2 * r2)).exp();
                let gr = g / r.max(1.0);
                let w_teeth = w_mouth * ((gr - 0.83) / 0.08).clamp(0.0, 1.0) * ((lum - 115.0) / 35.0).clamp(0.0, 1.0);
                if w_teeth > 1e-4 {
                    let yellow = (0.5 * (r + g) - b).max(0.0);
                    delta[i * 3] -= amt * 0.15 * w_teeth * yellow - amt * 4.0 * w_teeth;
                    delta[i * 3 + 1] += amt * 0.12 * w_teeth * yellow + amt * 5.0 * w_teeth;
                    delta[i * 3 + 2] += amt * 0.62 * w_teeth * yellow + amt * 6.0 * w_teeth;
                }
            }
        }
    }
    delta
}

#[allow(clippy::too_many_arguments)]
fn compute_face_crop_delta(
    crop255: &[f32],
    cw: usize,
    ch: usize,
    mask_crop: &[f32],
    face: FaceBox,
    x0: usize,
    y0: usize,
    lms: Option<&Landmarks5>,
    blemish: f32,
    eyes_teeth: f32,
    under_eye: f32,
) -> Vec<f32> {
    let sc = FACE_WORK_PX / face[2].max(1.0);
    let ww = ((cw as f32 * sc).round() as usize).max(16);
    let wh = ((ch as f32 * sc).round() as usize).max(16);
    let work = resize_rgb_f32(crop255, cw, ch, ww, wh);
    let sx = ww as f32 / cw as f32;
    let sy = wh as f32 / ch as f32;
    let face_w = [
        (face[0] - x0 as f32) * sx,
        (face[1] - y0 as f32) * sy,
        face[2] * sx,
        face[3] * sy,
    ];
    let lms_w: Landmarks5 = if let Some(l) = lms {
        let mut arr = [[0.0f32; 2]; 5];
        for k in 0..5 {
            arr[k] = [(l[k][0] - x0 as f32) * sx, (l[k][1] - y0 as f32) * sy];
        }
        arr
    } else {
        default_landmarks_for_face(face_w)
    };

    let mut delta_w = vec![0.0f32; ww * wh * 3];
    if blemish > 1e-4 {
        let m_w = resize_plane_bilinear(mask_crop, cw, ch, ww, wh);
        let safe_w = safe_skin_weights_work(&work, &m_w, &lms_w, ww, wh);
        let d_b = heal_blemishes_work(&work, &safe_w, ww, wh, blemish);
        for i in 0..delta_w.len() {
            delta_w[i] += d_b[i];
        }
    }
    if under_eye > 1e-4 {
        let d_u = soften_under_eye_work(&work, &lms_w, ww, wh, under_eye);
        for i in 0..delta_w.len() {
            delta_w[i] += d_u[i];
        }
    }
    if eyes_teeth > 1e-4 {
        let d_e = enhance_eyes_teeth_work(&work, &lms_w, ww, wh, eyes_teeth);
        for i in 0..delta_w.len() {
            delta_w[i] += d_e[i];
        }
    }

    // Smooth border feather so face crop blends invisibly
    let feather = (0.06 * ww.min(wh) as f32).max(4.0);
    for y in 0..wh {
        let by = (y.min(wh - 1 - y) as f32 / feather).clamp(0.0, 1.0);
        for x in 0..ww {
            let bx = (x.min(ww - 1 - x) as f32 / feather).clamp(0.0, 1.0);
            let f = by.min(bx);
            let i = (y * ww + x) * 3;
            delta_w[i] *= f;
            delta_w[i + 1] *= f;
            delta_w[i + 2] *= f;
        }
    }

    resize_rgb_f32(&delta_w, ww, wh, cw, ch)
}

/// Apply resolution-independent Two-Band Blemish Auto-Heal, Under-Eye Dark-Circle Softener,
/// and Anatomical Eyes/Teeth enhancement on an 8-bit RGB image.
#[allow(clippy::too_many_arguments)]
pub fn apply_portrait_details_u8(
    rgb8: &[u8],
    w: usize,
    h: usize,
    skin_mask: &[f32],
    faces: &[FaceBox],
    lms: Option<&[Landmarks5]>,
    blemish: f32,
    eyes_teeth: f32,
    under_eye: f32,
) -> Vec<u8> {
    if faces.is_empty()
        || w == 0
        || h == 0
        || (blemish <= 1e-4 && eyes_teeth <= 1e-4 && under_eye <= 1e-4)
    {
        return rgb8.to_vec();
    }
    let mut out = rgb8.to_vec();
    for (idx, &face) in faces.iter().enumerate() {
        let [fx, fy, fw, fh] = face;
        if fw < 16.0 || fh < 16.0 {
            continue;
        }
        let pad = 0.35 * fw.max(fh);
        let x0 = ((fx - pad).round() as isize).max(0) as usize;
        let y0 = ((fy - pad).round() as isize).max(0) as usize;
        let x1 = ((fx + fw + pad).round() as isize).min(w as isize) as usize;
        let y1 = ((fy + fh + pad).round() as isize).min(h as isize) as usize;
        let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        if cw < 16 || ch < 16 {
            continue;
        }
        let mut crop255 = vec![0.0f32; cw * ch * 3];
        let mut mask_c = vec![0.0f32; cw * ch];
        for yy in 0..ch {
            for xx in 0..cw {
                let si = (y0 + yy) * w + (x0 + xx);
                let ci = yy * cw + xx;
                crop255[ci * 3] = out[si * 3] as f32;
                crop255[ci * 3 + 1] = out[si * 3 + 1] as f32;
                crop255[ci * 3 + 2] = out[si * 3 + 2] as f32;
                mask_c[ci] = skin_mask.get(si).copied().unwrap_or(0.0);
            }
        }
        let lm = lms.and_then(|l| l.get(idx));
        let delta = compute_face_crop_delta(
            &crop255, cw, ch, &mask_c, face, x0, y0, lm, blemish, eyes_teeth, under_eye,
        );
        for yy in 0..ch {
            for xx in 0..cw {
                let si = ((y0 + yy) * w + (x0 + xx)) * 3;
                let ci = (yy * cw + xx) * 3;
                for c in 0..3 {
                    out[si + c] = (crop255[ci + c] + delta[ci + c] + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

/// Apply resolution-independent Portrait Details natively on true 16-bit (`u16` 0..65535) images.
#[allow(clippy::too_many_arguments)]
pub fn apply_portrait_details_u16(
    rgb16: &[u16],
    w: usize,
    h: usize,
    skin_mask: &[f32],
    faces: &[FaceBox],
    lms: Option<&[Landmarks5]>,
    blemish: f32,
    eyes_teeth: f32,
    under_eye: f32,
) -> Vec<u16> {
    if faces.is_empty()
        || w == 0
        || h == 0
        || (blemish <= 1e-4 && eyes_teeth <= 1e-4 && under_eye <= 1e-4)
    {
        return rgb16.to_vec();
    }
    let to_255 = 255.0 / 65535.0f32;
    let from_255 = 65535.0 / 255.0f32;
    let mut out = rgb16.to_vec();
    for (idx, &face) in faces.iter().enumerate() {
        let [fx, fy, fw, fh] = face;
        if fw < 16.0 || fh < 16.0 {
            continue;
        }
        let pad = 0.35 * fw.max(fh);
        let x0 = ((fx - pad).round() as isize).max(0) as usize;
        let y0 = ((fy - pad).round() as isize).max(0) as usize;
        let x1 = ((fx + fw + pad).round() as isize).min(w as isize) as usize;
        let y1 = ((fy + fh + pad).round() as isize).min(h as isize) as usize;
        let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        if cw < 16 || ch < 16 {
            continue;
        }
        let mut crop255 = vec![0.0f32; cw * ch * 3];
        let mut mask_c = vec![0.0f32; cw * ch];
        for yy in 0..ch {
            for xx in 0..cw {
                let si = (y0 + yy) * w + (x0 + xx);
                let ci = yy * cw + xx;
                crop255[ci * 3] = out[si * 3] as f32 * to_255;
                crop255[ci * 3 + 1] = out[si * 3 + 1] as f32 * to_255;
                crop255[ci * 3 + 2] = out[si * 3 + 2] as f32 * to_255;
                mask_c[ci] = skin_mask.get(si).copied().unwrap_or(0.0);
            }
        }
        let lm = lms.and_then(|l| l.get(idx));
        let delta = compute_face_crop_delta(
            &crop255, cw, ch, &mask_c, face, x0, y0, lm, blemish, eyes_teeth, under_eye,
        );
        for yy in 0..ch {
            for xx in 0..cw {
                let si = ((y0 + yy) * w + (x0 + xx)) * 3;
                let ci = (yy * cw + xx) * 3;
                for c in 0..3 {
                    let v = out[si + c] as f32 + delta[ci + c] * from_255 + 0.5;
                    out[si + c] = v.clamp(0.0, 65535.0) as u16;
                }
            }
        }
    }
    out
}

fn dist_pt_seg(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let ab2 = abx * abx + aby * aby;
    if ab2 <= 1e-6 {
        return (px - ax).hypot(py - ay);
    }
    let t = (((px - ax) * abx + (py - ay) * aby) / ab2).clamp(0.0, 1.0);
    (px - (ax + t * abx)).hypot(py - (ay + t * aby))
}

fn apply_heal_stroke_crop255(crop: &mut [f32], cw: usize, ch: usize, loc_pts: &[[f32; 2]], r: f32) {
    let n = cw * ch;
    let r_dil = r * 1.22;
    let mut target = vec![false; n];
    let mut target_f = vec![0.0f32; n];
    let mut target_pts = Vec::new();
    for y in 0..ch {
        for x in 0..cw {
            let mut min_d = f32::INFINITY;
            if loc_pts.len() == 1 {
                min_d = (x as f32 - loc_pts[0][0]).hypot(y as f32 - loc_pts[0][1]);
            } else {
                for seg in loc_pts.windows(2) {
                    min_d = min_d.min(dist_pt_seg(
                        x as f32, y as f32, seg[0][0], seg[0][1], seg[1][0], seg[1][1],
                    ));
                }
            }
            if min_d <= r_dil {
                let i = y * cw + x;
                target[i] = true;
                target_f[i] = 1.0;
                target_pts.push((x, y));
            }
        }
    }
    if target_pts.is_empty() {
        return;
    }

    // Frequency separation: low (tone/colour) + high (pores)
    let sig = (0.34 * r).clamp(1.35, 6.5);
    let mut ch_src = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for i in 0..n {
        ch_src[0][i] = crop[i * 3];
        ch_src[1][i] = crop[i * 3 + 1];
        ch_src[2][i] = crop[i * 3 + 2];
    }
    let low = [
        gaussian_blur_f32(&ch_src[0], cw, ch, sig),
        gaussian_blur_f32(&ch_src[1], cw, ch, sig),
        gaussian_blur_f32(&ch_src[2], cw, ch, sig),
    ];
    let high = [
        (0..n).map(|i| ch_src[0][i] - low[0][i]).collect::<Vec<f32>>(),
        (0..n).map(|i| ch_src[1][i] - low[1][i]).collect::<Vec<f32>>(),
        (0..n).map(|i| ch_src[2][i] - low[2][i]).collect::<Vec<f32>>(),
    ];

    // Smooth clean-ring low-frequency inpainting (harmonic / normalized Gaussian outside target)
    let w_clean: Vec<f32> = (0..n).map(|i| if target[i] { 0.0 } else { 1.0 }).collect();
    let inpaint_sig = (r * 0.85).max(2.0);
    let den = gaussian_blur_f32(&w_clean, cw, ch, inpaint_sig);
    let mut healed_low = low.clone();
    for c in 0..3 {
        let masked: Vec<f32> = (0..n).map(|i| low[c][i] * w_clean[i]).collect();
        let num = gaussian_blur_f32(&masked, cw, ch, inpaint_sig);
        for &(x, y) in &target_pts {
            let i = y * cw + x;
            if den[i] > 1e-5 {
                healed_low[c][i] = num[i] / den[i];
            }
        }
    }

    // Best clean neighbour pore-texture transfer (8 cardinal/diagonal directions)
    let mut target_mean = [0.0f32; 3];
    for &(x, y) in &target_pts {
        let i = y * cw + x;
        for c in 0..3 {
            target_mean[c] += healed_low[c][i];
        }
    }
    let inv_t = 1.0 / target_pts.len() as f32;
    for c in &mut target_mean {
        *c *= inv_t;
    }

    let dirs: [(isize, isize); 8] = [
        (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1),
    ];
    let shift_d = ((2.35 * r).round() as isize).max((r as isize) * 2 + 3);
    let mut best_shift: Option<(isize, isize)> = None;
    let mut best_cost = f32::INFINITY;

    for (dx_u, dy_u) in dirs {
        let ox = dx_u * shift_d;
        let oy = dy_u * shift_d;
        let mut valid = true;
        let mut cmean = [0.0f32; 3];
        for &(x, y) in &target_pts {
            let sx = x as isize + ox;
            let sy = y as isize + oy;
            if sx < 1 || sx >= cw as isize - 1 || sy < 1 || sy >= ch as isize - 1 {
                valid = false;
                break;
            }
            let si = (sy as usize) * cw + (sx as usize);
            if target[si] {
                valid = false;
                break;
            }
            cmean[0] += low[0][si];
            cmean[1] += low[1][si];
            cmean[2] += low[2][si];
        }
        if !valid {
            continue;
        }
        for c in &mut cmean {
            *c *= inv_t;
        }
        let col_diff = ((cmean[0] - target_mean[0]).powi(2)
            + (cmean[1] - target_mean[1]).powi(2)
            + (cmean[2] - target_mean[2]).powi(2))
        .sqrt();
        if col_diff < best_cost {
            best_cost = col_diff;
            best_shift = Some((ox, oy));
        }
    }

    let mut healed_high = high.clone();
    if let Some((ox, oy)) = best_shift {
        for &(x, y) in &target_pts {
            let di = y * cw + x;
            let si = ((y as isize + oy) as usize) * cw + ((x as isize + ox) as usize);
            for c in 0..3 {
                healed_high[c][di] = high[c][si];
            }
        }
    }

    let alpha_bl = gaussian_blur_f32(&target_f, cw, ch, (0.32 * r).max(1.2));
    for i in 0..n {
        let a = (alpha_bl[i] * 1.18).clamp(0.0, 1.0);
        if a > 1e-4 {
            for c in 0..3 {
                let dst_v = (healed_low[c][i] + healed_high[c][i]).clamp(0.0, 255.0);
                crop[i * 3 + c] = crop[i * 3 + c] * (1.0 - a) + dst_v * a;
            }
        }
    }
}

/// Non-destructive Frequency-Separated Pore-Preserving Healing Brush (`Usuń Q`) on 8-bit RGB.
pub fn apply_heal_strokes_u8(rgb8: &[u8], w: usize, h: usize, strokes: &[HealStroke]) -> Vec<u8> {
    if strokes.is_empty() || w == 0 || h == 0 || rgb8.len() != w * h * 3 {
        return rgb8.to_vec();
    }
    let mut out = rgb8.to_vec();
    for st in strokes {
        if st.points.is_empty() {
            continue;
        }
        let r = (st.size * w as f32).round().max(2.0);
        let pad = (3.8 * r).round().max(24.0) as usize;
        let pts_px: Vec<[f32; 2]> = st
            .points
            .iter()
            .map(|p| [
                (p[0] * w as f32).clamp(0.0, (w - 1) as f32),
                (p[1] * h as f32).clamp(0.0, (h - 1) as f32),
            ])
            .collect();
        let min_x = pts_px.iter().map(|p| p[0] as usize).min().unwrap_or(0);
        let max_x = pts_px.iter().map(|p| p[0] as usize).max().unwrap_or(0);
        let min_y = pts_px.iter().map(|p| p[1] as usize).min().unwrap_or(0);
        let max_y = pts_px.iter().map(|p| p[1] as usize).max().unwrap_or(0);
        let x0 = min_x.saturating_sub(pad);
        let y0 = min_y.saturating_sub(pad);
        let x1 = (max_x + pad + 1).min(w);
        let y1 = (max_y + pad + 1).min(h);
        let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        if cw < 8 || ch < 8 {
            continue;
        }
        let mut crop = vec![0.0f32; cw * ch * 3];
        for yy in 0..ch {
            for xx in 0..cw {
                let si = ((y0 + yy) * w + (x0 + xx)) * 3;
                let ci = (yy * cw + xx) * 3;
                crop[ci] = out[si] as f32;
                crop[ci + 1] = out[si + 1] as f32;
                crop[ci + 2] = out[si + 2] as f32;
            }
        }
        let loc_pts: Vec<[f32; 2]> = pts_px.iter().map(|p| [p[0] - x0 as f32, p[1] - y0 as f32]).collect();
        apply_heal_stroke_crop255(&mut crop, cw, ch, &loc_pts, r);
        for yy in 0..ch {
            for xx in 0..cw {
                let si = ((y0 + yy) * w + (x0 + xx)) * 3;
                let ci = (yy * cw + xx) * 3;
                out[si] = (crop[ci] + 0.5).clamp(0.0, 255.0) as u8;
                out[si + 1] = (crop[ci + 1] + 0.5).clamp(0.0, 255.0) as u8;
                out[si + 2] = (crop[ci + 2] + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Non-destructive Frequency-Separated Pore-Preserving Healing Brush (`Usuń Q`) natively in true 16-bit (`u16`).
pub fn apply_heal_strokes_u16(rgb16: &[u16], w: usize, h: usize, strokes: &[HealStroke]) -> Vec<u16> {
    if strokes.is_empty() || w == 0 || h == 0 || rgb16.len() != w * h * 3 {
        return rgb16.to_vec();
    }
    let to_255 = 255.0 / 65535.0f32;
    let from_255 = 65535.0 / 255.0f32;
    let mut out = rgb16.to_vec();
    for st in strokes {
        if st.points.is_empty() {
            continue;
        }
        let r = (st.size * w as f32).round().max(2.0);
        let pad = (3.8 * r).round().max(24.0) as usize;
        let pts_px: Vec<[f32; 2]> = st
            .points
            .iter()
            .map(|p| [
                (p[0] * w as f32).clamp(0.0, (w - 1) as f32),
                (p[1] * h as f32).clamp(0.0, (h - 1) as f32),
            ])
            .collect();
        let min_x = pts_px.iter().map(|p| p[0] as usize).min().unwrap_or(0);
        let max_x = pts_px.iter().map(|p| p[0] as usize).max().unwrap_or(0);
        let min_y = pts_px.iter().map(|p| p[1] as usize).min().unwrap_or(0);
        let max_y = pts_px.iter().map(|p| p[1] as usize).max().unwrap_or(0);
        let x0 = min_x.saturating_sub(pad);
        let y0 = min_y.saturating_sub(pad);
        let x1 = (max_x + pad + 1).min(w);
        let y1 = (max_y + pad + 1).min(h);
        let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        if cw < 8 || ch < 8 {
            continue;
        }
        let mut crop = vec![0.0f32; cw * ch * 3];
        for yy in 0..ch {
            for xx in 0..cw {
                let si = ((y0 + yy) * w + (x0 + xx)) * 3;
                let ci = (yy * cw + xx) * 3;
                crop[ci] = out[si] as f32 * to_255;
                crop[ci + 1] = out[si + 1] as f32 * to_255;
                crop[ci + 2] = out[si + 2] as f32 * to_255;
            }
        }
        let loc_pts: Vec<[f32; 2]> = pts_px.iter().map(|p| [p[0] - x0 as f32, p[1] - y0 as f32]).collect();
        apply_heal_stroke_crop255(&mut crop, cw, ch, &loc_pts, r);
        for yy in 0..ch {
            for xx in 0..cw {
                let si = ((y0 + yy) * w + (x0 + xx)) * 3;
                let ci = (yy * cw + xx) * 3;
                out[si] = (crop[ci] * from_255 + 0.5).clamp(0.0, 65535.0) as u16;
                out[si + 1] = (crop[ci + 1] * from_255 + 0.5).clamp(0.0, 65535.0) as u16;
                out[si + 2] = (crop[ci + 2] * from_255 + 0.5).clamp(0.0, 65535.0) as u16;
            }
        }
    }
    out
}
