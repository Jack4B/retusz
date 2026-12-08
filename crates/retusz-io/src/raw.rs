//! Studio RAW colour & Filmic DRT engine (`camera`, `studio`, `linear`) in pure Rust.
//!
//! Matches `retusz/rawio.py` (v0.9.2–v0.9.4):
//! - ISO 22028-2 ProPhoto RGB (ROMM D50) -> Bradford-adapted Linear sRGB (D65) with luminance- and
//!   hue-preserving soft gamut compression (zero negative shadow/primary clipping).
//! - 3-channel chromaticity-preserving filmic highlight shoulder (`STUDIO_KNEE = 0.74`,
//!   `STUDIO_HEADROOM = 1.65`) retaining > +1.1 EV of sensor highlight recovery without magenta cast.
//! - Three profiles (`Camera`, `Studio`, `Linear`) with 8-bit ordered-Bayer dithered output AND
//!   true 16-bit (`u16`) end-to-end development.
//! - Fast embedded JPEG preview extractor for instant Library thumbnails & `camera` profile calibration,
//!   plus Malvar-He-Cutler (2004) Bayer demosaicing for 16-bit linear CFA DNG/RAW frames.
//! Author: Jack4B.

use rayon::prelude::*;
use retusz_core::color::{lin_to_srgb_scalar, srgb_to_lin_scalar};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const RAW_EXTS: &[&str] = &[
    "nef", "nrw", "cr2", "cr3", "arw", "dng", "raf", "orf", "rw2", "pef", "srw",
];

pub const STUDIO_KNEE: f32 = 0.74;
pub const STUDIO_HEADROOM: f32 = 1.65;

/// Row-normalised Bradford-adapted ProPhoto RGB (ROMM D50) -> Linear sRGB (D65) matrix.
/// Matches `_M_PROPHOTO_TO_SRGB` in `retusz/rawio.py` to 7 significant digits.
const M_PROPHOTO_TO_SRGB: [[f32; 3]; 3] = [
    [2.034193, -0.727420, -0.306766],
    [-0.228811, 1.231729, -0.002922],
    [-0.008565, -0.153273, 1.161839],
];

const BAYER_8X8: [[f32; 8]; 8] = [
    [0.0, 32.0, 8.0, 40.0, 2.0, 34.0, 10.0, 42.0],
    [48.0, 16.0, 56.0, 24.0, 50.0, 18.0, 58.0, 26.0],
    [12.0, 44.0, 4.0, 36.0, 14.0, 46.0, 6.0, 38.0],
    [60.0, 28.0, 52.0, 20.0, 62.0, 30.0, 54.0, 22.0],
    [3.0, 35.0, 11.0, 43.0, 1.0, 33.0, 9.0, 41.0],
    [51.0, 19.0, 59.0, 27.0, 49.0, 17.0, 57.0, 25.0],
    [15.0, 47.0, 7.0, 39.0, 13.0, 45.0, 5.0, 37.0],
    [63.0, 31.0, 55.0, 23.0, 61.0, 29.0, 53.0, 21.0],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RawProfile {
    Camera,
    Studio,
    Linear,
}

impl Default for RawProfile {
    fn default() -> Self {
        Self::Camera
    }
}

impl RawProfile {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "studio" => Self::Studio,
            "linear" => Self::Linear,
            _ => Self::Camera,
        }
    }
}

/// Check if a file path has a supported camera RAW extension.
pub fn is_raw_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| RAW_EXTS.contains(&ext.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Convert a single linear ProPhoto RGB (ROMM D50) pixel into linear sRGB (D65) with luminance-
/// and hue-preserving soft gamut compression for out-of-sRGB-triangle colours, keeping super-white
/// `> 1.0` highlights intact for downstream highlight recovery.
#[inline]
pub fn prophoto_to_srgb_lin(pro: [f32; 3]) -> [f32; 3] {
    let p = [pro[0].max(0.0), pro[1].max(0.0), pro[2].max(0.0)];
    let lin = [
        M_PROPHOTO_TO_SRGB[0][0] * p[0] + M_PROPHOTO_TO_SRGB[0][1] * p[1] + M_PROPHOTO_TO_SRGB[0][2] * p[2],
        M_PROPHOTO_TO_SRGB[1][0] * p[0] + M_PROPHOTO_TO_SRGB[1][1] * p[1] + M_PROPHOTO_TO_SRGB[1][2] * p[2],
        M_PROPHOTO_TO_SRGB[2][0] * p[0] + M_PROPHOTO_TO_SRGB[2][1] * p[1] + M_PROPHOTO_TO_SRGB[2][2] * p[2],
    ];
    let mn = lin[0].min(lin[1]).min(lin[2]);
    if mn >= 0.0 {
        return lin;
    }
    let y = (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]).max(0.0);
    let t = (y / (y - mn).max(1e-6)).clamp(0.0, 1.0);
    [
        (y + t * (lin[0] - y)).max(0.0),
        (y + t * (lin[1] - y)).max(0.0),
        (y + t * (lin[2] - y)).max(0.0),
    ]
}

/// Chromaticity-preserving 3-channel filmic highlight shoulder in linear sRGB:
/// compresses by `max(R, G, B)` so warm portrait skin ratios stay invariant above `knee`,
/// retaining > +1.1 EV of sensor highlight headroom and rolling extreme speculars toward white.
#[inline]
pub fn shoulder_rgb(lin: [f32; 3], knee: f32, headroom: f32) -> [f32; 3] {
    let x = [lin[0].max(0.0), lin[1].max(0.0), lin[2].max(0.0)];
    let mx = x[0].max(x[1]).max(x[2]);
    if mx <= knee {
        return [x[0].clamp(0.0, 1.0), x[1].clamp(0.0, 1.0), x[2].clamp(0.0, 1.0)];
    }
    let span = ((1.0 - knee) * headroom).max(1e-4);
    let mx_out = knee + (1.0 - knee) * (1.0 - (-(mx - knee) / span).exp());
    let scale = mx_out / mx.max(1e-6);
    let desat = ((mx - 1.55) / 1.80).clamp(0.0, 1.0).powi(2);
    [
        (x[0] * scale * (1.0 - desat) + mx_out * desat).clamp(0.0, 1.0),
        (x[1] * scale * (1.0 - desat) + mx_out * desat).clamp(0.0, 1.0),
        (x[2] * scale * (1.0 - desat) + mx_out * desat).clamp(0.0, 1.0),
    ]
}

/// Luminance- and neutral-preserving linear sRGB saturation matrix.
pub fn sat_matrix(sat: f32) -> [[f32; 3]; 3] {
    let y = [0.2126f32, 0.7152, 0.0722];
    let mut m = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let eye = if r == c { 1.0 } else { 0.0 };
            m[r][c] = (1.0 - sat) * y[c] + sat * eye;
        }
    }
    m
}

/// Studio RAW development parameters derived from the active `RawProfile` (and optional embedded preview).
#[derive(Debug, Clone)]
pub struct RawDevelopSpec {
    pub profile: RawProfile,
    pub gain: f32,
    pub black_point: f32,
    pub knee: f32,
    pub headroom: f32,
    pub color_mtx: [[f32; 3]; 3],
    pub s_curve_strength: f32,
}

impl RawDevelopSpec {
    /// Build a calibrated `RawDevelopSpec` for a 16-bit linear ProPhoto RGB frame.
    /// When `profile == RawProfile::Camera` and an embedded camera JPEG preview (`preview_rgb8`) is
    /// provided, automatically aligns linear exposure gain to the camera ISP midtone anchor.
    pub fn for_frame(
        pro_u16: &[u16],
        w: usize,
        h: usize,
        profile: RawProfile,
        preview_rgb8: Option<&[u8]>,
    ) -> Self {
        let step = ((w * h) / 8192).max(1);
        let mut lums = Vec::new();
        let inv65535 = 1.0 / 65535.0f32;
        let mut idx = 0usize;
        while idx < w * h {
            let p = [
                pro_u16[idx * 3] as f32 * inv65535,
                pro_u16[idx * 3 + 1] as f32 * inv65535,
                pro_u16[idx * 3 + 2] as f32 * inv65535,
            ];
            let s = prophoto_to_srgb_lin(p);
            let y = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
            lums.push(y);
            idx += step;
        }
        lums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p01 = if lums.is_empty() { 0.0 } else { lums[lums.len() / 100] };
        let p50 = if lums.is_empty() { 0.18 } else { lums[lums.len() / 2] };

        let target_lin = if profile == RawProfile::Camera {
            if let Some(prev) = preview_rgb8 {
                let mut p_lums = Vec::new();
                let pstep = ((prev.len() / 3) / 4096).max(1);
                let mut i = 0usize;
                while i * 3 + 2 < prev.len() {
                    let r = srgb_to_lin_scalar(prev[i * 3] as f32 / 255.0);
                    let g = srgb_to_lin_scalar(prev[i * 3 + 1] as f32 / 255.0);
                    let b = srgb_to_lin_scalar(prev[i * 3 + 2] as f32 / 255.0);
                    p_lums.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
                    i += pstep;
                }
                p_lums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                if p_lums.is_empty() { 0.18 } else { p_lums[p_lums.len() / 2].clamp(0.05, 0.55) }
            } else {
                0.18
            }
        } else {
            0.18
        };

        let gain = if profile == RawProfile::Linear {
            1.0
        } else {
            (target_lin / p50.max(0.015)).clamp(0.5, 4.5)
        };

        match profile {
            RawProfile::Linear => Self {
                profile,
                gain,
                black_point: 0.0,
                knee: STUDIO_KNEE,
                headroom: STUDIO_HEADROOM,
                color_mtx: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                s_curve_strength: 0.0,
            },
            RawProfile::Studio => Self {
                profile,
                gain,
                black_point: (p01 * 0.45).clamp(0.0, 0.012),
                knee: STUDIO_KNEE,
                headroom: STUDIO_HEADROOM,
                color_mtx: sat_matrix(1.18),
                s_curve_strength: 0.18,
            },
            RawProfile::Camera => Self {
                profile,
                gain,
                black_point: (p01 * 0.35).clamp(0.0, 0.010),
                knee: STUDIO_KNEE,
                headroom: STUDIO_HEADROOM,
                color_mtx: sat_matrix(1.12),
                s_curve_strength: 0.14,
            },
        }
    }
}

#[inline]
fn develop_pixel_srgb01(pro: [f32; 3], spec: &RawDevelopSpec) -> [f32; 3] {
    let mut lin = prophoto_to_srgb_lin(pro);
    for c in &mut lin {
        *c = ((*c - spec.black_point).max(0.0)) * spec.gain;
    }
    let m = &spec.color_mtx;
    let c_lin = [
        (m[0][0] * lin[0] + m[0][1] * lin[1] + m[0][2] * lin[2]).max(0.0),
        (m[1][0] * lin[0] + m[1][1] * lin[1] + m[1][2] * lin[2]).max(0.0),
        (m[2][0] * lin[0] + m[2][1] * lin[1] + m[2][2] * lin[2]).max(0.0),
    ];
    let sh = shoulder_rgb(c_lin, spec.knee, spec.headroom);
    let mut srgb = [
        lin_to_srgb_scalar(sh[0]),
        lin_to_srgb_scalar(sh[1]),
        lin_to_srgb_scalar(sh[2]),
    ];
    if spec.s_curve_strength > 1e-4 {
        let k = spec.s_curve_strength;
        for v in &mut srgb {
            let x = v.clamp(0.0, 1.0);
            // Smooth C1 midtone S-curve pinned at 0 and 1
            let s = x * x * (3.0 - 2.0 * x);
            *v = (x + k * (s - x)).clamp(0.0, 1.0);
        }
    }
    srgb
}

/// Develop a 16-bit linear ProPhoto RGB frame into true 16-bit sRGB (`u16` 0..65535).
pub fn develop_prophoto_u16(pro_u16: &[u16], w: usize, h: usize, spec: &RawDevelopSpec) -> Vec<u16> {
    let n = w * h;
    let inv65535 = 1.0 / 65535.0f32;
    let mut out = vec![0u16; n * 3];
    out.par_chunks_mut(3)
        .zip(pro_u16.par_chunks(3))
        .for_each(|(dst, src)| {
            let s = develop_pixel_srgb01(
                [src[0] as f32 * inv65535, src[1] as f32 * inv65535, src[2] as f32 * inv65535],
                spec,
            );
            dst[0] = (s[0] * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            dst[1] = (s[1] * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            dst[2] = (s[2] * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
        });
    out
}

/// Develop a 16-bit linear ProPhoto RGB frame into 8-bit sRGB with 8×8 ordered Bayer dithering
/// (eliminates sky/backdrop banding after strong grading).
pub fn develop_prophoto_u8(pro_u16: &[u16], w: usize, h: usize, spec: &RawDevelopSpec) -> Vec<u8> {
    let n = w * h;
    let inv65535 = 1.0 / 65535.0f32;
    let mut out = vec![0u8; n * 3];
    out.par_chunks_mut(w * 3)
        .zip(pro_u16.par_chunks(w * 3))
        .enumerate()
        .for_each(|(y, (dst_row, src_row))| {
            let b_row = &BAYER_8X8[y & 7];
            for x in 0..w {
                let dither = (b_row[x & 7] + 0.5) / 64.0 - 0.5;
                let s = develop_pixel_srgb01(
                    [
                        src_row[x * 3] as f32 * inv65535,
                        src_row[x * 3 + 1] as f32 * inv65535,
                        src_row[x * 3 + 2] as f32 * inv65535,
                    ],
                    spec,
                );
                dst_row[x * 3] = (s[0] * 255.0 + 0.5 + dither).floor().clamp(0.0, 255.0) as u8;
                dst_row[x * 3 + 1] = (s[1] * 255.0 + 0.5 + dither).floor().clamp(0.0, 255.0) as u8;
                dst_row[x * 3 + 2] = (s[2] * 255.0 + 0.5 + dither).floor().clamp(0.0, 255.0) as u8;
            }
        });
    out
}

/// Bayer CFA pattern for Malvar-He-Cutler (2004) gradient-corrected demosaicing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayerPattern {
    Rggb,
    Bggr,
    Grbg,
    Gbrg,
}

/// Malvar-He-Cutler (ICASSP 2004) linear-light 5×5 gradient-corrected Bayer demosaicing for 16-bit CFA frames.
pub fn demosaic_bayer_u16(cfa: &[u16], w: usize, h: usize, pat: BayerPattern) -> Vec<u16> {
    if w < 5 || h < 5 || cfa.len() != w * h {
        return vec![0u16; w * h * 3];
    }
    let at = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, w as isize - 1) as usize;
        let cy = y.clamp(0, h as isize - 1) as usize;
        cfa[cy * w + cx] as f32
    };
    let (rx, ry) = match pat {
        BayerPattern::Rggb => (0usize, 0usize),
        BayerPattern::Grbg => (1, 0),
        BayerPattern::Gbrg => (0, 1),
        BayerPattern::Bggr => (1, 1),
    };

    let mut out = vec![0u16; w * h * 3];
    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        let yi = y as isize;
        for x in 0..w {
            let xi = x as isize;
            let c = at(xi, yi);
            let is_r = (x & 1) == rx && (y & 1) == ry;
            let is_b = (x & 1) != rx && (y & 1) != ry;

            let (r, g, b) = if is_r || is_b {
                let g_est = (4.0 * c
                    + 2.0 * (at(xi - 1, yi) + at(xi + 1, yi) + at(xi, yi - 1) + at(xi, yi + 1))
                    - (at(xi - 2, yi) + at(xi + 2, yi) + at(xi, yi - 2) + at(xi, yi + 2)))
                    * 0.125;
                let opp = (6.0 * c
                    + 2.0 * (at(xi - 1, yi - 1) + at(xi + 1, yi - 1) + at(xi - 1, yi + 1) + at(xi + 1, yi + 1))
                    - 1.5 * (at(xi - 2, yi) + at(xi + 2, yi) + at(xi, yi - 2) + at(xi, yi + 2)))
                    * 0.125;
                if is_r { (c, g_est, opp) } else { (opp, g_est, c) }
            } else {
                let row_has_r = (y & 1) == ry;
                let h_val = (5.0 * c
                    + 4.0 * (at(xi - 1, yi) + at(xi + 1, yi))
                    - (at(xi - 2, yi) + at(xi + 2, yi) + at(xi - 1, yi - 1) + at(xi + 1, yi - 1) + at(xi - 1, yi + 1) + at(xi + 1, yi + 1))
                    + 0.5 * (at(xi, yi - 2) + at(xi, yi + 2)))
                    * 0.125;
                let v_val = (5.0 * c
                    + 4.0 * (at(xi, yi - 1) + at(xi, yi + 1))
                    - (at(xi, yi - 2) + at(xi, yi + 2) + at(xi - 1, yi - 1) + at(xi + 1, yi - 1) + at(xi - 1, yi + 1) + at(xi + 1, yi + 1))
                    + 0.5 * (at(xi - 2, yi) + at(xi + 2, yi)))
                    * 0.125;
                if row_has_r { (h_val, c, v_val) } else { (v_val, c, h_val) }
            };

            row[x * 3] = r.clamp(0.0, 65535.0) as u16;
            row[x * 3 + 1] = g.clamp(0.0, 65535.0) as u16;
            row[x * 3 + 2] = b.clamp(0.0, 65535.0) as u16;
        }
    });
    out
}

/// Scan a RAW/DNG byte stream for the largest embedded JPEG preview (`FFD8 .. FFD9`),
/// enabling instant Library thumbnails and `RawProfile::Camera` ISP calibration.
pub fn extract_embedded_jpeg(bytes: &[u8]) -> Option<&[u8]> {
    let mut best: Option<&[u8]> = None;
    let mut i = 0usize;
    while i + 4 < bytes.len() {
        if bytes[i] == 0xFF && bytes[i + 1] == 0xD8 && bytes[i + 2] == 0xFF {
            let start = i;
            // Find matching FFD9 end-of-image
            let mut j = i + 3;
            while j + 1 < bytes.len() {
                if bytes[j] == 0xFF && bytes[j + 1] == 0xD9 {
                    let slice = &bytes[start..=j + 1];
                    if slice.len() >= 1024 && best.map(|b| slice.len() > b.len()).unwrap_or(true) {
                        best = Some(slice);
                    }
                    i = j + 2;
                    break;
                }
                j += 1;
            }
            if j + 1 >= bytes.len() {
                break;
            }
        } else {
            i += 1;
        }
    }
    best
}
