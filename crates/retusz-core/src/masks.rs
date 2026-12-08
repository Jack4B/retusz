//! Non-destructive Local Adjustment Masks (`Maski L`): Linear Gradient and Radial Mask
//! with smoothstep feathering, invert option, and independent tonal/colour sliders
//! (`exposure`, `contrast`, `highlights`, `shadows`, `temp`, `tint`, `saturation`).
//! Identical math for 8-bit interactive preview and true 16-bit export (ΔE₀₀ < 0.3).
//! Author: Jack4B.

use crate::color::{lin_to_srgb, srgb_to_lin};
use crate::tone::{apply_exposure_lin, apply_tone_lin, lin_to_oklab, oklab_to_lin_gamut};
use crate::wb::{apply_bradford01_mat, bradford_matrix};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

/// Geometry of a local adjustment mask in normalized `[0..1]` image coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MaskKind {
    /// Linear gradient from full strength (`1.0`) at `(x0, y0)` smoothly falling off to `0.0` at `(x1, y1)`.
    Linear {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    },
    /// Elliptical radial mask centered at `(cx, cy)` with semi-axes `(rx, ry)`, `feather` in `0.02..=1.0`, and optional `invert`.
    Radial {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        feather: f32,
        #[serde(default)]
        invert: bool,
    },
}

/// Independent non-destructive local adjustment layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalMask {
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub shape: MaskKind,
    #[serde(default)]
    pub exposure: f32,   // -2.0 .. +2.0 EV
    #[serde(default)]
    pub contrast: f32,   // -1.0 .. +1.0
    #[serde(default)]
    pub highlights: f32, // -1.0 .. +1.0
    #[serde(default)]
    pub shadows: f32,    // -1.0 .. +1.0
    #[serde(default)]
    pub temp: f32,       // -1.0 .. +1.0
    #[serde(default)]
    pub tint: f32,       // -1.0 .. +1.0
    #[serde(default)]
    pub saturation: f32, // -1.0 .. +1.0
}

impl LocalMask {
    /// Create a default sky/top linear gradient mask.
    pub fn new_linear(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            enabled: true,
            shape: MaskKind::Linear {
                x0: 0.5,
                y0: 0.12,
                x1: 0.5,
                y1: 0.55,
            },
            exposure: -0.35,
            contrast: 0.0,
            highlights: -0.20,
            shadows: 0.0,
            temp: 0.0,
            tint: 0.0,
            saturation: 0.0,
        }
    }

    /// Create a default center portrait radial spotlight mask.
    pub fn new_radial(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            enabled: true,
            shape: MaskKind::Radial {
                cx: 0.5,
                cy: 0.45,
                rx: 0.28,
                ry: 0.34,
                feather: 0.55,
                invert: false,
            },
            exposure: 0.25,
            contrast: 0.08,
            highlights: 0.0,
            shadows: 0.12,
            temp: 0.0,
            tint: 0.0,
            saturation: 0.0,
        }
    }

    pub fn is_noop(&self) -> bool {
        !self.enabled
            || (self.exposure.abs() < 1e-4
                && self.contrast.abs() < 1e-4
                && self.highlights.abs() < 1e-4
                && self.shadows.abs() < 1e-4
                && self.temp.abs() < 1e-4
                && self.tint.abs() < 1e-4
                && self.saturation.abs() < 1e-4)
    }

    pub fn clamped(mut self) -> Self {
        self.exposure = self.exposure.clamp(-2.0, 2.0);
        self.contrast = self.contrast.clamp(-1.0, 1.0);
        self.highlights = self.highlights.clamp(-1.0, 1.0);
        self.shadows = self.shadows.clamp(-1.0, 1.0);
        self.temp = self.temp.clamp(-1.0, 1.0);
        self.tint = self.tint.clamp(-1.0, 1.0);
        self.saturation = self.saturation.clamp(-1.0, 1.0);
        match &mut self.shape {
            MaskKind::Linear { x0, y0, x1, y1 } => {
                *x0 = x0.clamp(-0.5, 1.5);
                *y0 = y0.clamp(-0.5, 1.5);
                *x1 = x1.clamp(-0.5, 1.5);
                *y1 = y1.clamp(-0.5, 1.5);
            }
            MaskKind::Radial {
                cx,
                cy,
                rx,
                ry,
                feather,
                ..
            } => {
                *cx = cx.clamp(-0.5, 1.5);
                *cy = cy.clamp(-0.5, 1.5);
                *rx = rx.clamp(0.02, 1.5);
                *ry = ry.clamp(0.02, 1.5);
                *feather = feather.clamp(0.02, 1.0);
            }
        }
        self
    }

    /// Evaluate smooth mask weight `[0.0..=1.0]` at normalized coordinates `(nx, ny)`.
    #[inline]
    pub fn weight_at(&self, nx: f32, ny: f32) -> f32 {
        match self.shape {
            MaskKind::Linear { x0, y0, x1, y1 } => {
                let dx = x1 - x0;
                let dy = y1 - y0;
                let len2 = dx * dx + dy * dy;
                if len2 < 1e-6 {
                    return 0.0;
                }
                let t = (((nx - x0) * dx + (ny - y0) * dy) / len2).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                1.0 - s
            }
            MaskKind::Radial {
                cx,
                cy,
                rx,
                ry,
                feather,
                invert,
            } => {
                let inv_rx = 1.0 / rx.max(0.02);
                let inv_ry = 1.0 / ry.max(0.02);
                let u = (nx - cx) * inv_rx;
                let v = (ny - cy) * inv_ry;
                let d = (u * u + v * v).sqrt();
                let f = feather.clamp(0.02, 1.0);
                let inner = (1.0 - f).max(0.0);
                let w = if d <= inner {
                    1.0
                } else if d >= 1.0 {
                    0.0
                } else {
                    let t = ((d - inner) / (1.0 - inner).max(1e-4)).clamp(0.0, 1.0);
                    1.0 - t * t * (3.0 - 2.0 * t)
                };
                if invert { 1.0 - w } else { w }
            }
        }
    }
}

pub fn has_active_local_masks(masks: &[LocalMask]) -> bool {
    masks.iter().any(|m| !m.is_noop())
}

#[inline]
fn apply_single_mask_srgb01(
    mut srgb: [f32; 3],
    m: &LocalMask,
    w: f32,
    wb_mat: Option<&[[f32; 3]; 3]>,
) -> [f32; 3] {
    if w <= 1e-5 {
        return srgb;
    }
    if let Some(mat) = wb_mat {
        let wb_rgb = apply_bradford01_mat(srgb, mat);
        srgb = [
            srgb[0] + w * (wb_rgb[0] - srgb[0]),
            srgb[1] + w * (wb_rgb[1] - srgb[1]),
            srgb[2] + w * (wb_rgb[2] - srgb[2]),
        ];
    }
    let mut lin = srgb_to_lin(srgb);
    if m.exposure.abs() > 1e-4 {
        lin = apply_exposure_lin(lin, m.exposure * w);
    }
    if m.contrast.abs() > 1e-4 || m.highlights.abs() > 1e-4 || m.shadows.abs() > 1e-4 {
        lin = apply_tone_lin(
            lin,
            m.contrast * w,
            m.highlights * w,
            m.shadows * w,
            0.0,
            0.0,
        );
    }
    if m.saturation.abs() > 1e-4 {
        let mut ok = lin_to_oklab(lin);
        let scale = (1.0 + m.saturation * w).clamp(0.0, 2.0);
        ok[1] *= scale;
        ok[2] *= scale;
        lin = oklab_to_lin_gamut(ok);
    }
    lin_to_srgb(lin)
}

/// Apply all enabled local masks in parallel to an 8-bit RGB image.
pub fn apply_local_masks_u8(rgb8: &[u8], w: usize, h: usize, masks: &[LocalMask]) -> Vec<u8> {
    if w == 0 || h == 0 || rgb8.len() != w * h * 3 || !has_active_local_masks(masks) {
        return rgb8.to_vec();
    }
    let active: Vec<(&LocalMask, Option<[[f32; 3]; 3]>)> = masks
        .iter()
        .filter(|m| !m.is_noop())
        .map(|m| {
            let wb = (m.temp.abs() > 1e-4 || m.tint.abs() > 1e-4)
                .then(|| bradford_matrix(m.temp, m.tint));
            (m, wb)
        })
        .collect();

    let mut out = vec![0u8; rgb8.len()];
    let inv_w = 1.0 / w.max(1) as f32;
    let inv_h = 1.0 / h.max(1) as f32;

    out.par_chunks_mut(w * 3)
        .zip(rgb8.par_chunks(w * 3))
        .enumerate()
        .for_each(|(y, (dst_row, src_row))| {
            let ny = (y as f32 + 0.5) * inv_h;
            for x in 0..w {
                let nx = (x as f32 + 0.5) * inv_w;
                let mut c = [
                    src_row[x * 3] as f32 / 255.0,
                    src_row[x * 3 + 1] as f32 / 255.0,
                    src_row[x * 3 + 2] as f32 / 255.0,
                ];
                for &(mask, ref wb) in &active {
                    let mw = mask.weight_at(nx, ny);
                    if mw > 1e-4 {
                        c = apply_single_mask_srgb01(c, mask, mw, wb.as_ref());
                    }
                }
                dst_row[x * 3] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst_row[x * 3 + 1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst_row[x * 3 + 2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        });
    out
}

/// Apply all enabled local masks in parallel to a true 16-bit RGB image (`u16` 0..65535).
pub fn apply_local_masks_u16(rgb16: &[u16], w: usize, h: usize, masks: &[LocalMask]) -> Vec<u16> {
    if w == 0 || h == 0 || rgb16.len() != w * h * 3 || !has_active_local_masks(masks) {
        return rgb16.to_vec();
    }
    let active: Vec<(&LocalMask, Option<[[f32; 3]; 3]>)> = masks
        .iter()
        .filter(|m| !m.is_noop())
        .map(|m| {
            let wb = (m.temp.abs() > 1e-4 || m.tint.abs() > 1e-4)
                .then(|| bradford_matrix(m.temp, m.tint));
            (m, wb)
        })
        .collect();

    let mut out = vec![0u16; rgb16.len()];
    let inv_w = 1.0 / w.max(1) as f32;
    let inv_h = 1.0 / h.max(1) as f32;
    let inv65535 = 1.0 / 65535.0f32;

    out.par_chunks_mut(w * 3)
        .zip(rgb16.par_chunks(w * 3))
        .enumerate()
        .for_each(|(y, (dst_row, src_row))| {
            let ny = (y as f32 + 0.5) * inv_h;
            for x in 0..w {
                let nx = (x as f32 + 0.5) * inv_w;
                let mut c = [
                    src_row[x * 3] as f32 * inv65535,
                    src_row[x * 3 + 1] as f32 * inv65535,
                    src_row[x * 3 + 2] as f32 * inv65535,
                ];
                for &(mask, ref wb) in &active {
                    let mw = mask.weight_at(nx, ny);
                    if mw > 1e-4 {
                        c = apply_single_mask_srgb01(c, mask, mw, wb.as_ref());
                    }
                }
                dst_row[x * 3] = (c[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                dst_row[x * 3 + 1] = (c[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                dst_row[x * 3 + 2] = (c[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            }
        });
    out
}

/// Overlay a translucent crimson rubylith mask preview onto an 8-bit preview buffer.
pub fn apply_mask_rubylith_u8(rgb8: &mut [u8], w: usize, h: usize, mask: &LocalMask) {
    if w == 0 || h == 0 || rgb8.len() != w * h * 3 {
        return;
    }
    let inv_w = 1.0 / w.max(1) as f32;
    let inv_h = 1.0 / h.max(1) as f32;
    rgb8.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        let ny = (y as f32 + 0.5) * inv_h;
        for x in 0..w {
            let nx = (x as f32 + 0.5) * inv_w;
            let mw = mask.weight_at(nx, ny);
            if mw > 1e-3 {
                let a = 0.42 * mw;
                let r = row[x * 3] as f32;
                let g = row[x * 3 + 1] as f32;
                let b = row[x * 3 + 2] as f32;
                row[x * 3] = (r * (1.0 - a) + 235.0 * a).clamp(0.0, 255.0) as u8;
                row[x * 3 + 1] = (g * (1.0 - a) + 48.0 * a).clamp(0.0, 255.0) as u8;
                row[x * 3 + 2] = (b * (1.0 - a) + 56.0 * a).clamp(0.0, 255.0) as u8;
            }
        }
    });
}
