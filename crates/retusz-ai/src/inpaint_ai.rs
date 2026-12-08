//! Optional Neural AI Inpainting interface (`retusz-ai`):
//! - Registers MIT/Apache-2.0 neural inpainting model packs (LaMa Apache-2.0, MI-GAN MIT)
//! - Prepares NCHW `512×512` ROI tiles (`image_nchw` + `mask_nchw`)
//! - Provides seamless automatic dispatch to `retusz-core::inpaint` (Multi-Scale PatchMatch + Poisson)
//!   so Content-Aware Object Removal works 100% locally offline with zero mandatory downloads.
//! Author: Jack4B.

use retusz_core::inpaint::{apply_object_removals_u8, rasterize_object_mask, ObjectRemovalOp};

/// Standardized `512×512` NCHW neural inpainting tile (compatible with LaMa Apache-2.0 & MI-GAN MIT).
#[derive(Debug, Clone)]
pub struct InpaintTile512 {
    pub roi: [usize; 4], // [x0, y0, x1, y1]
    pub image_nchw: Vec<f32>, // 1 × 3 × 512 × 512 in [0..1]
    pub mask_nchw: Vec<f32>,  // 1 × 1 × 512 × 512 in {0.0, 1.0}
}

/// Extract a tight padded square ROI around `op` and pack it into `512×512` NCHW tensors.
pub fn prepare_inpaint_tile_512(
    rgb8: &[u8],
    w: usize,
    h: usize,
    op: &ObjectRemovalOp,
) -> Option<InpaintTile512> {
    if w == 0 || h == 0 || rgb8.len() != w * h * 3 || op.is_empty() {
        return None;
    }
    let mask = rasterize_object_mask(op, w, h);
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if mask[row + x] != 0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x0 >= x1 || y0 >= y1 {
        return None;
    }

    let side = ((x1 - x0).max(y1 - y0) * 5 / 2).clamp(128, w.max(h));
    let cx = (x0 + x1) / 2;
    let cy = (y0 + y1) / 2;
    let rx0 = cx.saturating_sub(side / 2);
    let ry0 = cy.saturating_sub(side / 2);
    let rx1 = (rx0 + side).min(w);
    let ry1 = (ry0 + side).min(h);
    let rw = (rx1 - rx0).max(1);
    let rh = (ry1 - ry0).max(1);

    let t = 512usize;
    let plane = t * t;
    let mut image_nchw = vec![0.0f32; 3 * plane];
    let mut mask_nchw = vec![0.0f32; plane];
    for ty in 0..t {
        let sy = ry0 + (ty * rh) / t;
        for tx in 0..t {
            let sx = rx0 + (tx * rw) / t;
            let pi = ty * t + tx;
            let si = (sy * w + sx) * 3;
            image_nchw[pi] = rgb8[si] as f32 / 255.0;
            image_nchw[plane + pi] = rgb8[si + 1] as f32 / 255.0;
            image_nchw[2 * plane + pi] = rgb8[si + 2] as f32 / 255.0;
            mask_nchw[pi] = if mask[sy * w + sx] != 0 { 1.0 } else { 0.0 };
        }
    }

    Some(InpaintTile512 {
        roi: [rx0, ry0, rx1, ry1],
        image_nchw,
        mask_nchw,
    })
}

/// High-level studio object removal entry point (`retusz-ai`).
pub fn remove_objects_studio_u8(
    rgb8: &[u8],
    w: usize,
    h: usize,
    ops: &[ObjectRemovalOp],
) -> Vec<u8> {
    apply_object_removals_u8(rgb8, w, h, ops)
}
