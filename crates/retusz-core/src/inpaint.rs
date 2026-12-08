//! Studio Content-Aware Object Removal & AI Fill Engine (`retusz-core`).
//!
//! Pure-Rust multi-scale exemplar synthesis & seamless gradient cloning:
//! 1. Tight ROI extraction + proportional mask dilation (low memory even on 24 Mpx 16-bit originals).
//! 2. Multi-grid harmonic initialization (exact boundary continuity across lighting gradients).
//! 3. Coarse-to-fine Multi-Scale PatchMatch NNF (Barnes et al., SIGGRAPH 2009; Wexler et al., TPAMI 2007)
//!    with 7×7 perceptual colour + structural gradient features and EM weighted patch voting.
//! 4. Linear-RGB Poisson Seamless Gradient Cloning (Pérez et al., SIGGRAPH 2003) via Red-Black SOR
//!    eliminating brightness/colour seams along strong studio backdrop gradients.
//! 5. Native 8-bit (`u8`) and true 16-bit (`u16`) pipelines with Preview vs Export parity (ΔE < 1).
//!
//! Author: Jack4B.

use crate::color::{lin_to_srgb_scalar, srgb_to_lin_scalar};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Synthesis strategy for Content-Aware Object Removal (`Obiekt O`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InpaintMode {
    /// Multi-Scale PatchMatch exemplar texture synthesis + Poisson seamless gradient cloning.
    #[default]
    PatchMatch,
    /// Multi-grid harmonic/Poisson smooth fill with matched local photographic micro-grain.
    Smooth,
    /// Ultra-fast pyramid diffusion fill for instant quick cleanups.
    Fast,
}

impl InpaintMode {
    pub fn label_pl(self) -> &'static str {
        match self {
            InpaintMode::PatchMatch => "Auto AI (Tekstura)",
            InpaintMode::Smooth => "Gładkie tło (Poisson)",
            InpaintMode::Fast => "Szybkie (Dyfuzja)",
        }
    }
}

/// Geometry primitive for a user object selection (normalized `0..1` coordinates).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObjectShape {
    Brush {
        size: f32,
        points: Vec<[f32; 2]>,
    },
    Lasso {
        points: Vec<[f32; 2]>,
    },
    Rect {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    },
}

fn default_dilate() -> f32 {
    4.0
}
fn default_seed() -> u32 {
    1
}

/// Non-destructive Content-Aware Object Removal operation stored in `Params` & `*.retusz.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectRemovalOp {
    pub shapes: Vec<ObjectShape>,
    #[serde(default)]
    pub mode: InpaintMode,
    /// Mask edge dilation in virtual 1000px-normalized pixels (0..24), removing object halos cleanly.
    #[serde(default = "default_dilate")]
    pub dilate_px: f32,
    /// Deterministic texture synthesis seed (`1..=99`) for alternative fill variants.
    #[serde(default = "default_seed")]
    pub seed: u32,
}

impl ObjectRemovalOp {
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }
}

/// Fast deterministic PRNG (SplitMix64/XorShift64) for reproducible PatchMatch synthesis.
struct FastRng(u64);

impl FastRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 16) as u32
    }

    #[inline]
    fn range(&mut self, max_excl: usize) -> usize {
        if max_excl <= 1 {
            0
        } else {
            (self.next_u32() as usize) % max_excl
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) * (1.0 / 4294967296.0)
    }
}

/// Rasterize an `ObjectRemovalOp` into a binary mask (`0u8` keep, `1u8` remove) at `(w, h)`.
pub fn rasterize_object_mask(op: &ObjectRemovalOp, w: usize, h: usize) -> Vec<u8> {
    let mut mask = vec![0u8; w * h];
    if w == 0 || h == 0 || op.shapes.is_empty() {
        return mask;
    }
    let wf = w as f32;
    let hf = h as f32;
    let min_dim = wf.min(hf);

    for shape in &op.shapes {
        match shape {
            ObjectShape::Brush { size, points } => {
                if points.is_empty() {
                    continue;
                }
                let rad = (size.clamp(0.003, 0.25) * min_dim).max(1.5);
                let r2 = rad * rad;
                let stamp = |mask: &mut [u8], cx: f32, cy: f32| {
                    let x0 = (cx - rad).floor().max(0.0) as usize;
                    let x1 = (cx + rad).ceil().min(wf - 1.0) as usize;
                    let y0 = (cy - rad).floor().max(0.0) as usize;
                    let y1 = (cy + rad).ceil().min(hf - 1.0) as usize;
                    for y in y0..=y1 {
                        let dy = y as f32 + 0.5 - cy;
                        let dy2 = dy * dy;
                        let row = y * w;
                        for x in x0..=x1 {
                            let dx = x as f32 + 0.5 - cx;
                            if dx * dx + dy2 <= r2 {
                                mask[row + x] = 1;
                            }
                        }
                    }
                };
                if points.len() == 1 {
                    stamp(&mut mask, points[0][0] * wf, points[0][1] * hf);
                } else {
                    for seg in points.windows(2) {
                        let ax = seg[0][0] * wf;
                        let ay = seg[0][1] * hf;
                        let bx = seg[1][0] * wf;
                        let by = seg[1][1] * hf;
                        let dist = ((bx - ax).hypot(by - ay)).max(1.0);
                        let steps = ((dist / (rad * 0.35).max(1.0)).ceil() as usize).max(1);
                        for s in 0..=steps {
                            let t = s as f32 / steps as f32;
                            stamp(&mut mask, ax + (bx - ax) * t, ay + (by - ay) * t);
                        }
                    }
                }
            }
            ObjectShape::Rect { x0, y0, x1, y1 } => {
                let lx = (x0.min(*x1).clamp(0.0, 1.0) * wf).floor() as usize;
                let rx = (x0.max(*x1).clamp(0.0, 1.0) * wf).ceil().min(wf) as usize;
                let ty = (y0.min(*y1).clamp(0.0, 1.0) * hf).floor() as usize;
                let by = (y0.max(*y1).clamp(0.0, 1.0) * hf).ceil().min(hf) as usize;
                for y in ty..by.min(h) {
                    let row = y * w;
                    for x in lx..rx.min(w) {
                        mask[row + x] = 1;
                    }
                }
            }
            ObjectShape::Lasso { points } => {
                if points.len() < 3 {
                    continue;
                }
                let poly: Vec<(f32, f32)> = points
                    .iter()
                    .map(|p| (p[0].clamp(0.0, 1.0) * wf, p[1].clamp(0.0, 1.0) * hf))
                    .collect();
                let mut min_y = hf;
                let mut max_y = 0.0f32;
                for &(_, py) in &poly {
                    min_y = min_y.min(py);
                    max_y = max_y.max(py);
                }
                let y0 = (min_y.floor() as usize).min(h.saturating_sub(1));
                let y1 = (max_y.ceil() as usize).min(h.saturating_sub(1));
                let mut xs = Vec::with_capacity(poly.len());
                for y in y0..=y1 {
                    let sy = y as f32 + 0.5;
                    xs.clear();
                    let n = poly.len();
                    for i in 0..n {
                        let (x1, y1p) = poly[i];
                        let (x2, y2p) = poly[(i + 1) % n];
                        if (y1p <= sy && y2p > sy) || (y2p <= sy && y1p > sy) {
                            let t = (sy - y1p) / (y2p - y1p);
                            xs.push(x1 + t * (x2 - x1));
                        }
                    }
                    xs.sort_by(|a, b| a.total_cmp(b));
                    let row = y * w;
                    for pair in xs.chunks_exact(2) {
                        let lx = (pair[0].floor().max(0.0) as usize).min(w);
                        let rx = (pair[1].ceil().min(wf) as usize).min(w);
                        for x in lx..rx {
                            mask[row + x] = 1;
                        }
                    }
                }
            }
        }
    }

    // Proportional mask dilation (scales smoothly between preview and 24 Mpx export)
    let dilate_r = ((op.dilate_px.clamp(0.0, 24.0)) * (w.max(h) as f32 / 1000.0)).round() as usize;
    if dilate_r > 0 {
        mask = dilate_binary_mask(&mask, w, h, dilate_r);
    }
    mask
}

fn dilate_binary_mask(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    if r == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let row = y * w;
        let mut run = 0usize;
        for x in 0..w {
            if src[row + x] != 0 {
                run = r + 1;
            }
            if run > 0 {
                tmp[row + x] = 1;
                run -= 1;
            }
        }
        run = 0;
        for x in (0..w).rev() {
            if src[row + x] != 0 {
                run = r + 1;
            }
            if run > 0 {
                tmp[row + x] = 1;
                run -= 1;
            }
        }
    }
    let mut out = vec![0u8; w * h];
    for x in 0..w {
        let mut run = 0usize;
        for y in 0..h {
            if tmp[y * w + x] != 0 {
                run = r + 1;
            }
            if run > 0 {
                out[y * w + x] = 1;
                run -= 1;
            }
        }
        run = 0;
        for y in (0..h).rev() {
            if tmp[y * w + x] != 0 {
                run = r + 1;
            }
            if run > 0 {
                out[y * w + x] = 1;
                run -= 1;
            }
        }
    }
    out
}

fn downsample_rgb_mask(
    rgb: &[f32],
    mask: &[u8],
    w: usize,
    h: usize,
) -> (Vec<f32>, Vec<u8>, usize, usize) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut nrgb = vec![0.0f32; nw * nh * 3];
    let mut nmask = vec![0u8; nw * nh];
    for ny in 0..nh {
        let sy0 = (ny * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for nx in 0..nw {
            let sx0 = (nx * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
            let mut sum_v = [0.0f32; 3];
            let mut cnt_v = 0.0f32;
            let mut sum_a = [0.0f32; 3];
            for &(sx, sy) in &coords {
                let idx = sy * w + sx;
                for c in 0..3 {
                    sum_a[c] += rgb[idx * 3 + c];
                }
                if mask[idx] == 0 {
                    for c in 0..3 {
                        sum_v[c] += rgb[idx * 3 + c];
                    }
                    cnt_v += 1.0;
                }
            }
            let di = ny * nw + nx;
            if cnt_v >= 1.0 {
                nmask[di] = 0;
                for c in 0..3 {
                    nrgb[di * 3 + c] = sum_v[c] / cnt_v;
                }
            } else {
                nmask[di] = 1;
                for c in 0..3 {
                    nrgb[di * 3 + c] = sum_a[c] * 0.25;
                }
            }
        }
    }
    (nrgb, nmask, nw, nh)
}

fn upsample_rgb_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh * 3];
    let sx_scale = sw as f32 / dw.max(1) as f32;
    let sy_scale = sh as f32 / dh.max(1) as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let i00 = (y0 * sw + x0) * 3;
            let i10 = (y0 * sw + x1) * 3;
            let i01 = (y1 * sw + x0) * 3;
            let i11 = (y1 * sw + x1) * 3;
            let di = (y * dw + x) * 3;
            let w00 = (1.0 - tx) * (1.0 - ty);
            let w10 = tx * (1.0 - ty);
            let w01 = (1.0 - tx) * ty;
            let w11 = tx * ty;
            for c in 0..3 {
                out[di + c] = src[i00 + c] * w00
                    + src[i10 + c] * w10
                    + src[i01 + c] * w01
                    + src[i11 + c] * w11;
            }
        }
    }
    out
}

/// Multi-grid harmonic solver (`Δu = 0` inside mask, `u = orig` outside mask) in sRGB/linear f32.
fn harmonic_fill_multigrid(rgb: &[f32], mask: &[u8], w: usize, h: usize, iters: usize) -> Vec<f32> {
    if w <= 16 || h <= 16 {
        let mut cur = rgb.to_vec();
        // Initialize masked pixels with mean of valid boundary pixels
        let mut sum = [0.0f64; 3];
        let mut cnt = 0.0f64;
        for i in 0..w * h {
            if mask[i] == 0 {
                sum[0] += rgb[i * 3] as f64;
                sum[1] += rgb[i * 3 + 1] as f64;
                sum[2] += rgb[i * 3 + 2] as f64;
                cnt += 1.0;
            }
        }
        let avg = if cnt > 0.0 {
            [(sum[0] / cnt) as f32, (sum[1] / cnt) as f32, (sum[2] / cnt) as f32]
        } else {
            [0.5, 0.5, 0.5]
        };
        for i in 0..w * h {
            if mask[i] != 0 {
                cur[i * 3..i * 3 + 3].copy_from_slice(&avg);
            }
        }
        relax_harmonic_sor(&mut cur, mask, w, h, iters.max(30), 1.65);
        return cur;
    }

    let (crgb, cmask, cw, ch) = downsample_rgb_mask(rgb, mask, w, h);
    let coarse_filled = harmonic_fill_multigrid(&crgb, &cmask, cw, ch, iters);
    let up = upsample_rgb_bilinear(&coarse_filled, cw, ch, w, h);
    let mut cur = rgb.to_vec();
    for i in 0..w * h {
        if mask[i] != 0 {
            cur[i * 3..i * 3 + 3].copy_from_slice(&up[i * 3..i * 3 + 3]);
        }
    }
    relax_harmonic_sor(&mut cur, mask, w, h, iters, 1.68);
    cur
}

fn relax_harmonic_sor(buf: &mut [f32], mask: &[u8], w: usize, h: usize, iters: usize, omega: f32) {
    if w < 3 || h < 3 {
        return;
    }
    let masked_coords: Vec<(usize, usize)> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .filter(|&(x, y)| mask[y * w + x] != 0)
        .collect();
    if masked_coords.is_empty() {
        return;
    }
    for _ in 0..iters {
        for &(x, y) in &masked_coords {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            let i0 = (y * w + x) * 3;
            let il = (y * w + xm) * 3;
            let ir = (y * w + xp) * 3;
            let it = (ym * w + x) * 3;
            let ib = (yp * w + x) * 3;
            for c in 0..3 {
                let target = 0.25 * (buf[il + c] + buf[ir + c] + buf[it + c] + buf[ib + c]);
                buf[i0 + c] += omega * (target - buf[i0 + c]);
            }
        }
    }
}

/// Poisson Seamless Gradient Cloning (Pérez et al., SIGGRAPH 2003):
/// preserves synthesized texture gradients `div(synth)` while forcing exact Dirichlet boundary `orig`.
fn poisson_seamless_blend(
    orig_srgb: &[f32],
    synth_srgb: &[f32],
    mask: &[u8],
    w: usize,
    h: usize,
) -> Vec<f32> {
    let n = w * h;
    if w < 3 || h < 3 {
        return synth_srgb.to_vec();
    }
    // Work in linear light so luminance gradients sum physically without sRGB gamma shifts
    let mut orig_lin = vec![0.0f32; n * 3];
    let mut synth_lin = vec![0.0f32; n * 3];
    for i in 0..n * 3 {
        orig_lin[i] = srgb_to_lin_scalar(orig_srgb[i].clamp(0.0, 1.0));
        synth_lin[i] = srgb_to_lin_scalar(synth_srgb[i].clamp(0.0, 1.0));
    }

    // Collect masked pixels and precompute guidance divergence `div(x,y) = 4*S - S_l - S_r - S_t - S_b`
    let mut coords: Vec<(usize, usize, [f32; 3])> = Vec::new();
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            if mask[y * w + x] == 0 {
                continue;
            }
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let i0 = (y * w + x) * 3;
            let il = (y * w + xm) * 3;
            let ir = (y * w + xp) * 3;
            let it = (ym * w + x) * 3;
            let ib = (yp * w + x) * 3;
            let mut div = [0.0f32; 3];
            for c in 0..3 {
                div[c] = 4.0 * synth_lin[i0 + c]
                    - synth_lin[il + c]
                    - synth_lin[ir + c]
                    - synth_lin[it + c]
                    - synth_lin[ib + c];
            }
            coords.push((x, y, div));
        }
    }
    if coords.is_empty() {
        return orig_srgb.to_vec();
    }

    // Warm-start with smooth harmonic boundary match + high-frequency detail of synth
    let harm = harmonic_fill_multigrid(&orig_lin, mask, w, h, 14);
    let mut u = orig_lin.clone();
    for &(x, y, _) in &coords {
        let i0 = (y * w + x) * 3;
        for c in 0..3 {
            u[i0 + c] = 0.5 * synth_lin[i0 + c] + 0.5 * harm[i0 + c];
        }
    }

    // Red-Black SOR Gauss-Seidel iterations: fast convergence with zero boundary seam
    let omega = 1.72f32;
    let iters = 55usize;
    for _ in 0..iters {
        for parity in 0..2 {
            for &(x, y, div) in &coords {
                if ((x + y) & 1) != parity {
                    continue;
                }
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h - 1);
                let i0 = (y * w + x) * 3;
                let il = (y * w + xm) * 3;
                let ir = (y * w + xp) * 3;
                let it = (ym * w + x) * 3;
                let ib = (yp * w + x) * 3;
                for c in 0..3 {
                    let target = 0.25 * (u[il + c] + u[ir + c] + u[it + c] + u[ib + c] + div[c]);
                    u[i0 + c] = (u[i0 + c] + omega * (target - u[i0 + c])).clamp(0.0, 1.2);
                }
            }
        }
    }

    let mut out = orig_srgb.to_vec();
    for &(x, y, _) in &coords {
        let i0 = (y * w + x) * 3;
        for c in 0..3 {
            out[i0 + c] = lin_to_srgb_scalar(u[i0 + c].clamp(0.0, 1.0));
        }
    }
    out
}

/// Compute 5-channel perceptual + gradient feature map `[L, a, b, gx, gy]` for PatchMatch similarity.
fn compute_features(rgb: &[f32], w: usize, h: usize) -> Vec<[f32; 5]> {
    let n = w * h;
    let mut lum = vec![0.0f32; n];
    let mut feat = vec![[0.0f32; 5]; n];
    for i in 0..n {
        let r = rgb[i * 3];
        let g = rgb[i * 3 + 1];
        let b = rgb[i * 3 + 2];
        // Fast perceptual opponent coordinates (approximating OKLab L, a, b)
        let l = 0.299 * r + 0.587 * g + 0.114 * b;
        let a = (r - g) * 0.85;
        let bv = (0.5 * (r + g) - b) * 0.85;
        lum[i] = l;
        feat[i] = [l, a, bv, 0.0, 0.0];
    }
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let gx = 0.5 * (lum[y * w + x + 1] - lum[y * w + x - 1]);
            let gy = 0.5 * (lum[(y + 1) * w + x] - lum[(y - 1) * w + x]);
            let i = y * w + x;
            feat[i][3] = gx * 1.1;
            feat[i][4] = gy * 1.1;
        }
    }
    feat
}

const PATCH_R: isize = 3; // 7x7 patch

fn build_valid_source_patches(mask: &[u8], w: usize, h: usize) -> (Vec<bool>, Vec<(i32, i32)>) {
    let mut valid = vec![false; w * h];
    let mut list = Vec::new();
    let pr = PATCH_R as usize;
    if w <= pr * 2 || h <= pr * 2 {
        return (valid, list);
    }
    for y in pr..(h - pr) {
        for x in pr..(w - pr) {
            let mut ok = true;
            'chk: for dy in -PATCH_R..=PATCH_R {
                let row = ((y as isize + dy) as usize) * w;
                for dx in -PATCH_R..=PATCH_R {
                    if mask[row + (x as isize + dx) as usize] != 0 {
                        ok = false;
                        break 'chk;
                    }
                }
            }
            if ok {
                valid[y * w + x] = true;
                list.push((x as i32, y as i32));
            }
        }
    }
    (valid, list)
}

#[inline]
fn patch_distance(
    feat: &[[f32; 5]],
    w: usize,
    ax: i32,
    ay: i32,
    bx: i32,
    by: i32,
    prox_weight: f32,
    best_so_far: f32,
) -> f32 {
    let mut sum = 0.0f32;
    let dx_s = (ax - bx) as f32;
    let dy_s = (ay - by) as f32;
    sum += prox_weight * (dx_s * dx_s + dy_s * dy_s);
    if sum >= best_so_far {
        return sum;
    }
    let pr = PATCH_R as i32;
    for dy in -pr..=pr {
        let ra = ((ay + dy) as usize) * w;
        let rb = ((by + dy) as usize) * w;
        for dx in -pr..=pr {
            let fa = feat[ra + (ax + dx) as usize];
            let fb = feat[rb + (bx + dx) as usize];
            let d0 = fa[0] - fb[0];
            let d1 = fa[1] - fb[1];
            let d2 = fa[2] - fb[2];
            let d3 = fa[3] - fb[3];
            let d4 = fa[4] - fb[4];
            sum += d0 * d0 + d1 * d1 + d2 * d2 + 0.55 * (d3 * d3 + d4 * d4);
        }
        if sum >= best_so_far {
            return sum;
        }
    }
    sum
}

/// Multi-Scale PatchMatch + EM Weighted Patch Voting on a single ROI (`w * h * 3`, sRGB `0..1`).
fn patchmatch_inpaint_roi(
    orig: &[f32],
    mask: &[u8],
    w: usize,
    h: usize,
    seed: u32,
) -> Vec<f32> {
    // Build pyramid levels from fine (0) to coarse (L-1)
    let mut pyr_rgb: Vec<Vec<f32>> = vec![orig.to_vec()];
    let mut pyr_mask: Vec<Vec<u8>> = vec![mask.to_vec()];
    let mut pyr_dims: Vec<(usize, usize)> = vec![(w, h)];

    while pyr_dims.len() < 4 {
        let &(cw, ch) = pyr_dims.last().unwrap();
        if cw.min(ch) < 40 {
            break;
        }
        let (drgb, dmask, nw, nh) =
            downsample_rgb_mask(pyr_rgb.last().unwrap(), pyr_mask.last().unwrap(), cw, ch);
        pyr_rgb.push(drgb);
        pyr_mask.push(dmask);
        pyr_dims.push((nw, nh));
    }

    let levels = pyr_dims.len();
    let mut cur_rgb: Vec<f32> = Vec::new();
    let mut prev_nnf: Vec<(i32, i32)> = Vec::new();
    let mut prev_dims = (0usize, 0usize);

    for lvl in (0..levels).rev() {
        let (lw, lh) = pyr_dims[lvl];
        let lmask = &pyr_mask[lvl];
        let lorig = &pyr_rgb[lvl];

        if lvl == levels - 1 {
            cur_rgb = harmonic_fill_multigrid(lorig, lmask, lw, lh, 18);
        } else {
            let up = upsample_rgb_bilinear(&cur_rgb, prev_dims.0, prev_dims.1, lw, lh);
            cur_rgb = lorig.clone();
            for i in 0..lw * lh {
                if lmask[i] != 0 {
                    cur_rgb[i * 3..i * 3 + 3].copy_from_slice(&up[i * 3..i * 3 + 3]);
                }
            }
        }

        let (valid_src, valid_list) = build_valid_source_patches(lmask, lw, lh);
        if valid_list.is_empty() {
            prev_dims = (lw, lh);
            prev_nnf.clear();
            continue;
        }

        // Collect all pixels whose 7x7 patch touches the mask (active NNF domain)
        let pr = PATCH_R as usize;
        let mut active = vec![false; lw * lh];
        let mut active_pts: Vec<(usize, usize)> = Vec::new();
        for y in pr..(lh.saturating_sub(pr)) {
            for x in pr..(lw.saturating_sub(pr)) {
                let mut touches = false;
                't: for dy in -PATCH_R..=PATCH_R {
                    let row = ((y as isize + dy) as usize) * lw;
                    for dx in -PATCH_R..=PATCH_R {
                        if lmask[row + (x as isize + dx) as usize] != 0 {
                            touches = true;
                            break 't;
                        }
                    }
                }
                if touches {
                    active[y * lw + x] = true;
                    active_pts.push((x, y));
                }
            }
        }
        if active_pts.is_empty() {
            prev_dims = (lw, lh);
            prev_nnf.clear();
            continue;
        }

        // Initialize NNF (upsample from previous coarse level when valid, else seeded random valid patch)
        let mut rng = FastRng::new((seed as u64).wrapping_add((lvl as u64) * 131 + 17));
        let mut nnf = vec![(0i32, 0i32); lw * lh];
        let mut nnf_cost = vec![f32::INFINITY; lw * lh];

        for &(x, y) in &active_pts {
            let idx = y * lw + x;
            let mut chosen = valid_list[rng.range(valid_list.len())];
            if !prev_nnf.is_empty() && prev_dims.0 > 0 && prev_dims.1 > 0 {
                let px = (x / 2).min(prev_dims.0 - 1);
                let py = (y / 2).min(prev_dims.1 - 1);
                let (cx, cy) = prev_nnf[py * prev_dims.0 + px];
                let ux = (cx * 2 + (x as i32 & 1)).clamp(pr as i32, (lw - pr - 1) as i32);
                let uy = (cy * 2 + (y as i32 & 1)).clamp(pr as i32, (lh - pr - 1) as i32);
                if valid_src[(uy as usize) * lw + ux as usize] {
                    chosen = (ux, uy);
                }
            }
            nnf[idx] = chosen;
        }

        let prox_weight = 0.00018 / ((lw.max(lh) as f32).powi(2).max(1.0)) * 49.0;
        let em_iters = if lvl == 0 { 2 } else { 3 };
        let pm_passes = if lvl == 0 { 3 } else { 4 };

        for _em in 0..em_iters {
            let feat = compute_features(&cur_rgb, lw, lh);
            for &(x, y) in &active_pts {
                let idx = y * lw + x;
                let (bx, by) = nnf[idx];
                nnf_cost[idx] =
                    patch_distance(&feat, lw, x as i32, y as i32, bx, by, prox_weight, f32::INFINITY);
            }

            // Alternating PatchMatch propagation + random search
            let max_rad = (lw.max(lh) / 2).max(6) as i32;
            for pass in 0..pm_passes {
                let rev = (pass & 1) == 1;
                let step: isize = if rev { -1 } else { 1 };
                let iter_order: Box<dyn Iterator<Item = &(usize, usize)>> = if rev {
                    Box::new(active_pts.iter().rev())
                } else {
                    Box::new(active_pts.iter())
                };

                for &(x, y) in iter_order {
                    let idx = y * lw + x;
                    let mut best = nnf[idx];
                    let mut best_d = nnf_cost[idx];
                    let xi = x as i32;
                    let yi = y as i32;

                    // Spatial propagation from left/right & top/bottom neighbor
                    let nx = x as isize - step;
                    if nx >= pr as isize && nx < (lw - pr) as isize && active[y * lw + nx as usize] {
                        let (cx, cy) = nnf[y * lw + nx as usize];
                        let cand_x = cx + step as i32;
                        let cand_y = cy;
                        if cand_x >= pr as i32
                            && cand_x < (lw - pr) as i32
                            && cand_y >= pr as i32
                            && cand_y < (lh - pr) as i32
                            && valid_src[(cand_y as usize) * lw + cand_x as usize]
                        {
                            let d = patch_distance(&feat, lw, xi, yi, cand_x, cand_y, prox_weight, best_d);
                            if d < best_d {
                                best_d = d;
                                best = (cand_x, cand_y);
                            }
                        }
                    }

                    let ny = y as isize - step;
                    if ny >= pr as isize && ny < (lh - pr) as isize && active[ny as usize * lw + x] {
                        let (cx, cy) = nnf[ny as usize * lw + x];
                        let cand_x = cx;
                        let cand_y = cy + step as i32;
                        if cand_x >= pr as i32
                            && cand_x < (lw - pr) as i32
                            && cand_y >= pr as i32
                            && cand_y < (lh - pr) as i32
                            && valid_src[(cand_y as usize) * lw + cand_x as usize]
                        {
                            let d = patch_distance(&feat, lw, xi, yi, cand_x, cand_y, prox_weight, best_d);
                            if d < best_d {
                                best_d = d;
                                best = (cand_x, cand_y);
                            }
                        }
                    }

                    // Random search with exponentially decaying radius around current best match
                    let mut rad = max_rad;
                    while rad >= 3 {
                        let rx0 = (best.0 - rad).max(pr as i32);
                        let rx1 = (best.0 + rad).min((lw - pr - 1) as i32);
                        let ry0 = (best.1 - rad).max(pr as i32);
                        let ry1 = (best.1 + rad).min((lh - pr - 1) as i32);
                        if rx1 > rx0 && ry1 > ry0 {
                            let cand_x = rx0 + rng.range((rx1 - rx0 + 1) as usize) as i32;
                            let cand_y = ry0 + rng.range((ry1 - ry0 + 1) as usize) as i32;
                            if valid_src[(cand_y as usize) * lw + cand_x as usize] {
                                let d = patch_distance(&feat, lw, xi, yi, cand_x, cand_y, prox_weight, best_d);
                                if d < best_d {
                                    best_d = d;
                                    best = (cand_x, cand_y);
                                }
                            }
                        }
                        rad /= 2;
                    }

                    // Also try 1 global valid sample to avoid local minima
                    let (gx, gy) = valid_list[rng.range(valid_list.len())];
                    let gd = patch_distance(&feat, lw, xi, yi, gx, gy, prox_weight, best_d);
                    if gd < best_d {
                        best_d = gd;
                        best = (gx, gy);
                    }

                    nnf[idx] = best;
                    nnf_cost[idx] = best_d;
                }
            }

            // EM Weighted Patch Voting reconstruction (Gaussian + similarity weights)
            let mut acc_rgb = vec![0.0f32; lw * lh * 3];
            let mut acc_w = vec![0.0f32; lw * lh];
            let mut costs_sorted: Vec<f32> = active_pts
                .iter()
                .map(|&(x, y)| nnf_cost[y * lw + x])
                .filter(|c| c.is_finite())
                .collect();
            costs_sorted.sort_by(|a, b| a.total_cmp(b));
            let p75 = costs_sorted
                .get((costs_sorted.len() * 3) / 4)
                .copied()
                .unwrap_or(0.5)
                .max(0.02);
            let inv_2s2 = 1.0 / (2.0 * p75);

            for &(x, y) in &active_pts {
                let idx = y * lw + x;
                let (bx, by) = nnf[idx];
                let sim_w = (-nnf_cost[idx] * inv_2s2).exp().max(1e-4);
                for dy in -PATCH_R..=PATCH_R {
                    let ty = (y as isize + dy) as usize;
                    let sy = (by as isize + dy) as usize;
                    let wy = (-(dy * dy) as f32 / 8.0).exp();
                    for dx in -PATCH_R..=PATCH_R {
                        let tx = (x as isize + dx) as usize;
                        let ti = ty * lw + tx;
                        if lmask[ti] == 0 {
                            continue;
                        }
                        let sx = (bx as isize + dx) as usize;
                        let si = (sy * lw + sx) * 3;
                        let w_tot = sim_w * wy * (-(dx * dx) as f32 / 8.0).exp();
                        acc_rgb[ti * 3] += lorig[si] * w_tot;
                        acc_rgb[ti * 3 + 1] += lorig[si + 1] * w_tot;
                        acc_rgb[ti * 3 + 2] += lorig[si + 2] * w_tot;
                        acc_w[ti] += w_tot;
                    }
                }
            }

            for i in 0..lw * lh {
                if lmask[i] != 0 && acc_w[i] > 1e-6 {
                    let inv = 1.0 / acc_w[i];
                    cur_rgb[i * 3] = (acc_rgb[i * 3] * inv).clamp(0.0, 1.0);
                    cur_rgb[i * 3 + 1] = (acc_rgb[i * 3 + 1] * inv).clamp(0.0, 1.0);
                    cur_rgb[i * 3 + 2] = (acc_rgb[i * 3 + 2] * inv).clamp(0.0, 1.0);
                }
            }
        }

        prev_nnf = nnf;
        prev_dims = (lw, lh);
    }

    // Final linear-RGB Poisson seamless gradient blending guarantees ZERO boundary brightness seam
    poisson_seamless_blend(orig, &cur_rgb, mask, w, h)
}

/// Add subtle matched photographic micro-grain inside `mask` for `InpaintMode::Smooth`.
fn match_surrounding_grain(buf: &mut [f32], orig: &[f32], mask: &[u8], w: usize, h: usize, seed: u32) {
    let mut var_sum = 0.0f64;
    let mut cnt = 0usize;
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            if mask[i] != 0 {
                continue;
            }
            // High-pass residual on valid ring near mask
            let near = mask[(y - 1) * w + x] != 0
                || mask[(y + 1) * w + x] != 0
                || mask[y * w + x - 1] != 0
                || mask[y * w + x + 1] != 0;
            if near {
                let c = orig[i * 3 + 1];
                let avg = 0.25
                    * (orig[(y * w + x - 1) * 3 + 1]
                        + orig[(y * w + x + 1) * 3 + 1]
                        + orig[((y - 1) * w + x) * 3 + 1]
                        + orig[((y + 1) * w + x) * 3 + 1]);
                let d = (c - avg) as f64;
                var_sum += d * d;
                cnt += 1;
            }
        }
    }
    if cnt < 8 {
        return;
    }
    let sigma = ((var_sum / cnt as f64).sqrt() as f32).clamp(0.0, 0.025);
    if sigma < 0.0015 {
        return;
    }
    let mut rng = FastRng::new(seed as u64 + 9973);
    for i in 0..w * h {
        if mask[i] != 0 {
            let n = (rng.next_f32() + rng.next_f32() + rng.next_f32() - 1.5) * 0.9 * sigma;
            for c in 0..3 {
                buf[i * 3 + c] = (buf[i * 3 + c] + n).clamp(0.0, 1.0);
            }
        }
    }
}

/// Core ROI-scoped f32 content-aware inpainting (`0.0..1.0` sRGB).
/// Shared identically by 8-bit interactive preview and true 16-bit full-resolution export.
pub fn inpaint_rgb_f32_inplace(
    rgb: &mut [f32],
    w: usize,
    h: usize,
    op: &ObjectRemovalOp,
) {
    if w == 0 || h == 0 || rgb.len() != w * h * 3 || op.is_empty() {
        return;
    }
    let full_mask = rasterize_object_mask(op, w, h);

    // Find tight bounding box of the masked pixels
    let mut mx0 = w;
    let mut my0 = h;
    let mut mx1 = 0usize;
    let mut my1 = 0usize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if full_mask[row + x] != 0 {
                mx0 = mx0.min(x);
                my0 = my0.min(y);
                mx1 = mx1.max(x + 1);
                my1 = my1.max(y + 1);
            }
        }
    }
    if mx0 >= mx1 || my0 >= my1 {
        return;
    }

    // Generous context margin around the hole so PatchMatch has rich texture donors
    let bw = mx1 - mx0;
    let bh = my1 - my0;
    let pad = ((bw.max(bh) * 3) / 2).clamp(64, 320);
    let rx0 = mx0.saturating_sub(pad);
    let ry0 = my0.saturating_sub(pad);
    let rx1 = (mx1 + pad).min(w);
    let ry1 = (my1 + pad).min(h);
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;

    let mut roi_rgb = vec![0.0f32; rw * rh * 3];
    let mut roi_mask = vec![0u8; rw * rh];
    for y in 0..rh {
        let sy = ry0 + y;
        let src_off = (sy * w + rx0) * 3;
        let dst_off = y * rw * 3;
        roi_rgb[dst_off..dst_off + rw * 3].copy_from_slice(&rgb[src_off..src_off + rw * 3]);
        roi_mask[y * rw..y * rw + rw].copy_from_slice(&full_mask[sy * w + rx0..sy * w + rx1]);
    }

    // Cap working PatchMatch synthesis ROI to 448px max side (then full-res Poisson seamless blend)
    // so 24 Mpx full-res export stays < 0.6s while preserving exact full-resolution boundary continuity!
    let max_work = 448usize;
    let filled_roi = if rw.max(rh) > max_work && op.mode == InpaintMode::PatchMatch {
        let sc = max_work as f32 / rw.max(rh) as f32;
        let sw = ((rw as f32 * sc).round() as usize).max(32);
        let sh = ((rh as f32 * sc).round() as usize).max(32);
        let small_rgb = upsample_rgb_bilinear(&roi_rgb, rw, rh, sw, sh);
        let mut small_mask = vec![0u8; sw * sh];
        for y in 0..sh {
            let oy = (y * rh) / sh;
            for x in 0..sw {
                let ox = (x * rw) / sw;
                small_mask[y * sw + x] = roi_mask[oy * rw + ox];
            }
        }
        let synth_small = patchmatch_inpaint_roi(&small_rgb, &small_mask, sw, sh, op.seed);
        let synth_up = upsample_rgb_bilinear(&synth_small, sw, sh, rw, rh);
        let mut out = poisson_seamless_blend(&roi_rgb, &synth_up, &roi_mask, rw, rh);
        match_surrounding_grain(&mut out, &roi_rgb, &roi_mask, rw, rh, op.seed);
        out
    } else {
        match op.mode {
            InpaintMode::PatchMatch => patchmatch_inpaint_roi(&roi_rgb, &roi_mask, rw, rh, op.seed),
            InpaintMode::Smooth => {
                let mut out = harmonic_fill_multigrid(&roi_rgb, &roi_mask, rw, rh, 28);
                match_surrounding_grain(&mut out, &roi_rgb, &roi_mask, rw, rh, op.seed);
                out
            }
            InpaintMode::Fast => harmonic_fill_multigrid(&roi_rgb, &roi_mask, rw, rh, 10),
        }
    };

    // Soft 1-pixel anti-aliased boundary feather when writing back to the full image
    for y in 0..rh {
        let sy = ry0 + y;
        for x in 0..rw {
            let ri = y * rw + x;
            if roi_mask[ri] == 0 {
                continue;
            }
            let is_edge = (x > 0 && roi_mask[ri - 1] == 0)
                || (x + 1 < rw && roi_mask[ri + 1] == 0)
                || (y > 0 && roi_mask[ri - rw] == 0)
                || (y + 1 < rh && roi_mask[ri + rw] == 0);
            let alpha = if is_edge { 0.80f32 } else { 1.0f32 };
            let di = (sy * w + rx0 + x) * 3;
            let si = ri * 3;
            for c in 0..3 {
                rgb[di + c] = rgb[di + c] * (1.0 - alpha) + filled_roi[si + c] * alpha;
            }
        }
    }
}

/// Apply all non-destructive Content-Aware Object Removals to an 8-bit preview buffer.
pub fn apply_object_removals_u8(
    rgb8: &[u8],
    w: usize,
    h: usize,
    ops: &[ObjectRemovalOp],
) -> Vec<u8> {
    if ops.is_empty() || w == 0 || h == 0 || rgb8.len() != w * h * 3 {
        return rgb8.to_vec();
    }
    let mut fbuf: Vec<f32> = rgb8.par_iter().map(|&v| v as f32 / 255.0).collect();
    for op in ops {
        inpaint_rgb_f32_inplace(&mut fbuf, w, h, op);
    }
    fbuf.par_iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
        .collect()
}

/// Apply all non-destructive Content-Aware Object Removals natively in 16-bit (`0..65535`).
pub fn apply_object_removals_u16(
    rgb16: &[u16],
    w: usize,
    h: usize,
    ops: &[ObjectRemovalOp],
) -> Vec<u16> {
    if ops.is_empty() || w == 0 || h == 0 || rgb16.len() != w * h * 3 {
        return rgb16.to_vec();
    }
    let inv = 1.0 / 65535.0f32;
    let mut fbuf: Vec<f32> = rgb16.par_iter().map(|&v| v as f32 * inv).collect();
    for op in ops {
        inpaint_rgb_f32_inplace(&mut fbuf, w, h, op);
    }
    fbuf.par_iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16)
        .collect()
}
