//! 3D Portrait Depth Estimation (`Depth Anything V2 Small` ONNX tensor preprocessing +
//! robust P1..P99.5 normalization + pure-Rust CIELAB luma/face-prior fallback).
//! Author: Jack4B.

use retusz_core::color::rgb01_to_lab;
use retusz_core::dnb::FaceBox;

pub const DEPTH_INPUT_SIDE: usize = 518;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Pluggable depth estimator backend (e.g. DirectML/ONNX Depth Anything V2 Small or pure-Rust fallback).
pub trait DepthEstimatorBackend: Send + Sync {
    fn estimate_depth(&self, rgb8: &[u8], w: usize, h: usize, faces_norm: &[FaceBox]) -> (Vec<f32>, usize, usize);
}

/// Compute Depth Anything V2 Small multiple-of-14 input dimensions `(nw, nh)` and NCHW float32 tensor
/// `[1, 3, nh, nw]` normalized with ImageNet mean/std (matches `retusz/engine/relight.py::depth_ai`).
pub fn preprocess_depth_nchw(rgb8: &[u8], w: usize, h: usize, target_side: usize) -> (Vec<f32>, usize, usize) {
    if w == 0 || h == 0 || rgb8.len() < w * h * 3 {
        return (Vec::new(), 0, 0);
    }
    let k = target_side as f32 / w.max(h) as f32;
    let nw = (((w as f32 * k / 14.0).round() as usize) * 14).max(14);
    let nh = (((h as f32 * k / 14.0).round() as usize) * 14).max(14);
    let plane = nw * nh;
    let mut tensor = vec![0.0f32; 3 * plane];
    let sx = w as f32 / nw as f32;
    let sy = h as f32 / nh as f32;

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
            let idx = y * nw + x;
            for c in 0..3 {
                let v00 = rgb8[(y0 * w + x0) * 3 + c] as f32;
                let v10 = rgb8[(y0 * w + x1) * 3 + c] as f32;
                let v01 = rgb8[(y1 * w + x0) * 3 + c] as f32;
                let v11 = rgb8[(y1 * w + x1) * 3 + c] as f32;
                let v01_f = ((v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy) / 255.0;
                tensor[c * plane + idx] = (v01_f - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }
    (tensor, nw, nh)
}

/// Robust P1..P99.5 normalization of raw inverse depth into `0.0..1.0` (bigger = closer).
pub fn normalize_depth_p1_p995(raw: &[f32]) -> Vec<f32> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut sorted = raw.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = sorted[(sorted.len() / 100).min(sorted.len() - 1)];
    let hi = sorted[((sorted.len() * 995) / 1000).min(sorted.len() - 1)];
    let span = (hi - lo).max(1e-6);
    raw.iter().map(|&v| ((v - lo) / span).clamp(0.0, 1.0)).collect()
}

/// Pure-Rust luminance + head/torso face-prior pseudo-depth fallback (matches `relight.py::depth_luma`).
/// Returns a `(w * h)` depth map in `0..1` ready directly for `retusz_core::relight::relight_gain_2axis`.
pub fn depth_luma_fallback(rgb8: &[u8], w: usize, h: usize, faces_norm: &[FaceBox]) -> Vec<f32> {
    let n = w * h;
    if n == 0 || rgb8.len() < n * 3 {
        return Vec::new();
    }
    let mut l_ch = vec![0.0f32; n];
    for i in 0..n {
        let lab = rgb01_to_lab([
            rgb8[i * 3] as f32 / 255.0,
            rgb8[i * 3 + 1] as f32 / 255.0,
            rgb8[i * 3 + 2] as f32 / 255.0,
        ]);
        l_ch[i] = lab[0] / 100.0;
    }
    let r = (w.max(h) / 48).max(2);
    let mut d: Vec<f32> = retusz_core::color::box_filter(&l_ch, w, h, r)
        .into_iter()
        .map(|v| v * 0.55)
        .collect();

    for &[fx, fy, fw, fh] in faces_norm {
        let cx = (fx + 0.5 * fw) * w as f32;
        let cy_head = (fy + 0.58 * fh) * h as f32;
        let rx_head = (0.72 * fw * w as f32).max(4.0);
        let ry_head = (0.98 * fh * h as f32).max(4.0);

        let cy_torso = (fy + 2.8 * fh) * h as f32;
        let rx_torso = (1.55 * fw * w as f32).max(8.0);
        let ry_torso = (2.4 * fh * h as f32).max(8.0);

        for y in 0..h {
            for x in 0..w {
                let r2h = ((x as f32 - cx) / rx_head).powi(2) + ((y as f32 - cy_head) / ry_head).powi(2);
                let r2t = ((x as f32 - cx) / rx_torso).powi(2) + ((y as f32 - cy_torso) / ry_torso).powi(2);
                let mut prior = 0.0f32;
                if r2h < 1.0 {
                    prior = prior.max(0.92 * (1.0 - 0.55 * r2h));
                }
                if r2t < 1.0 {
                    prior = prior.max(0.72 * (1.0 - 0.65 * r2t));
                }
                if prior > 0.0 {
                    let i = y * w + x;
                    d[i] = d[i].max(prior);
                }
            }
        }
    }
    normalize_depth_p1_p995(&d)
}
