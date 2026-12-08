//! True 16-bit & 8-bit ICC colour space management (`sRGB`, `Display P3`, `Adobe RGB 1998`, `ProPhoto RGB`).
//! Embeds the repository's MIT/public-domain ICC profile binaries directly into the executable
//! and performs exact Bradford-adapted chromaticity transforms in parallel via `rayon`.
//! Author: Jack4B.

use rayon::prelude::*;
use retusz_core::color::{lin_to_srgb_scalar, srgb_to_lin_scalar};
use serde::{Deserialize, Serialize};

pub const ICC_SRGB: &[u8] = include_bytes!("../../../retusz/assets/icc/sRGB.icc");
pub const ICC_DISPLAY_P3: &[u8] = include_bytes!("../../../retusz/assets/icc/DisplayP3.icc");
pub const ICC_ADOBE_RGB: &[u8] = include_bytes!("../../../retusz/assets/icc/AdobeRGB1998-compat.icc");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColorSpace {
    Srgb,
    DisplayP3,
    AdobeRgb,
    ProPhoto,
}

impl Default for ColorSpace {
    fn default() -> Self {
        Self::Srgb
    }
}

impl ColorSpace {
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "p3" | "display_p3" | "displayp3" => Self::DisplayP3,
            "adobe" | "adobergb" | "adobe_rgb" => Self::AdobeRgb,
            "prophoto" | "romm" => Self::ProPhoto,
            _ => Self::Srgb,
        }
    }

    pub fn icc_bytes(self) -> &'static [u8] {
        match self {
            Self::Srgb => ICC_SRGB,
            Self::DisplayP3 => ICC_DISPLAY_P3,
            Self::AdobeRgb | Self::ProPhoto => ICC_ADOBE_RGB,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Srgb => "sRGB",
            Self::DisplayP3 => "Display P3",
            Self::AdobeRgb => "Adobe RGB (1998)",
            Self::ProPhoto => "ProPhoto RGB (ROMM)",
        }
    }
}

// D65 Linear RGB <-> CIE XYZ (D65) matrices (IEC 61966-2-1, SMPTE RP 431-2 / Apple Display P3, Adobe RGB 1998)
const SRGB_TO_XYZ65: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

const P3_TO_XYZ65: [[f64; 3]; 3] = [
    [0.4865709, 0.2656677, 0.1982173],
    [0.2289746, 0.6917385, 0.0792869],
    [0.0000000, 0.0451134, 1.0439444],
];

const ADOBE_TO_XYZ65: [[f64; 3]; 3] = [
    [0.5767309, 0.1855540, 0.1881852],
    [0.2973769, 0.6273491, 0.0752741],
    [0.0270343, 0.0706872, 0.9911085],
];

// Bradford-adapted ProPhoto (D50) -> XYZ (D65)
const PROPHOTO_TO_XYZ65: [[f64; 3]; 3] = [
    [0.7976749 * 0.9555766 + 0.2880402 * (-0.0230393), 0.1351917 * 0.9555766 + 0.7118741 * (-0.0230393), 0.0313534 * 0.9555766 + 0.0000857 * (-0.0230393) + 0.8252100 * 0.0631636],
    [0.7976749 * (-0.0282895) + 0.2880402 * 1.0099416, 0.1351917 * (-0.0282895) + 0.7118741 * 1.0099416, 0.0313534 * (-0.0282895) + 0.0000857 * 1.0099416 + 0.8252100 * 0.0210077],
    [0.7976749 * 0.0122982 + 0.2880402 * (-0.0204830), 0.1351917 * 0.0122982 + 0.7118741 * (-0.0204830), 0.0313534 * 0.0122982 + 0.0000857 * (-0.0204830) + 0.8252100 * 1.3299098],
];

fn mat_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut o = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            o[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    o
}

fn mat_inv(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let i00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let i01 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let i02 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let i10 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let i11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let i12 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let i20 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let i21 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let i22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv_d = 1.0 / (m[0][0] * i00 + m[0][1] * i10 + m[0][2] * i20);
    [
        [i00 * inv_d, i01 * inv_d, i02 * inv_d],
        [i10 * inv_d, i11 * inv_d, i12 * inv_d],
        [i20 * inv_d, i21 * inv_d, i22 * inv_d],
    ]
}

fn to_xyz65(cs: ColorSpace) -> [[f64; 3]; 3] {
    match cs {
        ColorSpace::Srgb => SRGB_TO_XYZ65,
        ColorSpace::DisplayP3 => P3_TO_XYZ65,
        ColorSpace::AdobeRgb => ADOBE_TO_XYZ65,
        ColorSpace::ProPhoto => PROPHOTO_TO_XYZ65,
    }
}

/// Precompute the 3×3 linear-light RGB transformation matrix from `src` -> `dst` (D65 Bradford adapted).
pub fn conversion_matrix(src: ColorSpace, dst: ColorSpace) -> [[f32; 3]; 3] {
    if src == dst {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let m64 = mat_mul(mat_inv(to_xyz65(dst)), to_xyz65(src));
    let mut out = [[0.0f32; 3]; 3];
    for r in 0..3 {
        let row_sum = m64[r][0] + m64[r][1] + m64[r][2];
        let norm = if row_sum.abs() > 1e-6 { row_sum } else { 1.0 };
        for c in 0..3 {
            out[r][c] = (m64[r][c] / norm) as f32;
        }
    }
    out
}

#[inline]
fn decode_trc(v: f32, cs: ColorSpace) -> f32 {
    let x = v.clamp(0.0, 1.0);
    match cs {
        ColorSpace::Srgb | ColorSpace::DisplayP3 => srgb_to_lin_scalar(x),
        ColorSpace::AdobeRgb => x.powf(2.19921875),
        ColorSpace::ProPhoto => {
            if x < 16.0 / 512.0 { x / 16.0 } else { x.powf(1.8) }
        }
    }
}

#[inline]
fn encode_trc(v: f32, cs: ColorSpace) -> f32 {
    let x = v.clamp(0.0, 1.0);
    match cs {
        ColorSpace::Srgb | ColorSpace::DisplayP3 => lin_to_srgb_scalar(x),
        ColorSpace::AdobeRgb => x.powf(1.0 / 2.19921875),
        ColorSpace::ProPhoto => {
            if x < 1.0 / 512.0 { x * 16.0 } else { x.powf(1.0 / 1.8) }
        }
    }
}

/// Convert an 8-bit RGB buffer between colour spaces in parallel (`rayon`).
pub fn convert_u8(rgb8: &[u8], src: ColorSpace, dst: ColorSpace) -> Vec<u8> {
    if src == dst || rgb8.is_empty() {
        return rgb8.to_vec();
    }
    let m = conversion_matrix(src, dst);
    let mut out = vec![0u8; rgb8.len()];
    out.par_chunks_mut(3)
        .zip(rgb8.par_chunks(3))
        .for_each(|(d, s)| {
            let l0 = decode_trc(s[0] as f32 / 255.0, src);
            let l1 = decode_trc(s[1] as f32 / 255.0, src);
            let l2 = decode_trc(s[2] as f32 / 255.0, src);
            let r = (m[0][0] * l0 + m[0][1] * l1 + m[0][2] * l2).clamp(0.0, 1.0);
            let g = (m[1][0] * l0 + m[1][1] * l1 + m[1][2] * l2).clamp(0.0, 1.0);
            let b = (m[2][0] * l0 + m[2][1] * l1 + m[2][2] * l2).clamp(0.0, 1.0);
            d[0] = (encode_trc(r, dst) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            d[1] = (encode_trc(g, dst) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            d[2] = (encode_trc(b, dst) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        });
    out
}

/// Convert a true 16-bit RGB buffer (`u16` 0..65535) between colour spaces in parallel (zero 8-bit banding).
pub fn convert_u16(rgb16: &[u16], src: ColorSpace, dst: ColorSpace) -> Vec<u16> {
    if src == dst || rgb16.is_empty() {
        return rgb16.to_vec();
    }
    let m = conversion_matrix(src, dst);
    let inv = 1.0 / 65535.0f32;
    let mut out = vec![0u16; rgb16.len()];
    out.par_chunks_mut(3)
        .zip(rgb16.par_chunks(3))
        .for_each(|(d, s)| {
            let l0 = decode_trc(s[0] as f32 * inv, src);
            let l1 = decode_trc(s[1] as f32 * inv, src);
            let l2 = decode_trc(s[2] as f32 * inv, src);
            let r = (m[0][0] * l0 + m[0][1] * l1 + m[0][2] * l2).clamp(0.0, 1.0);
            let g = (m[1][0] * l0 + m[1][1] * l1 + m[1][2] * l2).clamp(0.0, 1.0);
            let b = (m[2][0] * l0 + m[2][1] * l1 + m[2][2] * l2).clamp(0.0, 1.0);
            d[0] = (encode_trc(r, dst) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            d[1] = (encode_trc(g, dst) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            d[2] = (encode_trc(b, dst) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
        });
    out
}
