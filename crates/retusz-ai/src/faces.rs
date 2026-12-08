//! Portrait face detection, 5-point landmark anatomical verification, cross-tile IoU NMS,
//! and pure-Rust multi-scale skin-blob portrait fallback (`retusz-ai`).
//! Author: Jack4B.

use retusz_core::dnb::FaceBox;
use retusz_core::skin_physics::Landmarks5;

/// A detected face with bounding box `[x, y, w, h]`, 5-point landmarks
/// `[right_eye, left_eye, nose, right_mouth, left_mouth]`, and confidence score.
#[derive(Debug, Clone, Copy)]
pub struct FaceDetection {
    pub box_px: FaceBox,
    pub landmarks: Landmarks5,
    pub score: f32,
}

/// Pluggable face detector backend (e.g. DirectML/ONNX YuNet or pure-Rust fallback).
pub trait FaceDetectorBackend: Send + Sync {
    fn detect(&self, rgb8: &[u8], w: usize, h: usize) -> Vec<FaceDetection>;
}

/// Two-stage anatomical landmark & core luminance plausibility check (matches `retusz/engine/faces.py`):
/// rejects background posters/patterns while keeping real faces wearing thick glasses.
pub fn verify_face_landmarks(rgb8: &[u8], w: usize, h: usize, box_px: FaceBox, lm: &Landmarks5) -> bool {
    let [x, y, bw, bh] = box_px;
    if bw < 10.0 || bh < 10.0 || w == 0 || h == 0 || rgb8.len() < w * h * 3 {
        return false;
    }
    let [e_r, e_l, nose, m_r, m_l] = *lm;
    let dx_e = (e_l[0] - e_r[0]).abs();
    let dy_e = (e_l[1] - e_r[1]).abs();
    let d_eyes = dx_e.hypot(dy_e);
    if !(0.14 * bw <= d_eyes && d_eyes <= 0.72 * bw) {
        return false;
    }
    if dy_e / dx_e.max(1e-3) > 0.72 {
        return false;
    }
    let e_mid_y = 0.5 * (e_r[1] + e_l[1]);
    let m_mid_y = 0.5 * (m_r[1] + m_l[1]);
    if m_mid_y <= e_mid_y + 0.10 * bh {
        return false;
    }
    if !(e_mid_y - 0.08 * bh <= nose[1] && nose[1] <= m_mid_y + 0.04 * bh) {
        return false;
    }
    let x0 = ((x + 0.2 * bw).floor() as isize).max(0) as usize;
    let x1 = ((x + 0.8 * bw).ceil() as isize).min(w as isize) as usize;
    let y0 = ((y + 0.2 * bh).floor() as isize).max(0) as usize;
    let y1 = ((y + 0.8 * bh).ceil() as isize).min(h as isize) as usize;
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return false;
    }
    let mut sum = 0.0f64;
    let mut cnt = 0u64;
    for yy in y0..y1 {
        for xx in x0..x1 {
            let i = (yy * w + xx) * 3;
            sum += (rgb8[i] as f64 + rgb8[i + 1] as f64 + rgb8[i + 2] as f64) / 3.0;
            cnt += 1;
        }
    }
    let mean = sum / cnt.max(1) as f64;
    (14.0..=249.0).contains(&mean)
}

/// Cross-tile / multi-scale greedy IoU non-maximum suppression.
pub fn nms_detections(dets: &[FaceDetection], iou_thr: f32) -> Vec<FaceDetection> {
    if dets.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..dets.len()).collect();
    order.sort_by(|&a, &b| {
        let sa = dets[a].score;
        let sb = dets[b].score;
        sb.partial_cmp(&sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                let aa = dets[a].box_px[2] * dets[a].box_px[3];
                let ab = dets[b].box_px[2] * dets[b].box_px[3];
                ab.partial_cmp(&aa).unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let mut kept: Vec<FaceDetection> = Vec::new();
    for i in order {
        let cand = dets[i];
        let [x1, y1, w1, h1] = cand.box_px;
        let a1 = (w1 * h1).max(1.0);
        let dup = kept.iter().any(|k| {
            let [x2, y2, w2, h2] = k.box_px;
            let ix0 = x1.max(x2);
            let iy0 = y1.max(y2);
            let ix1 = (x1 + w1).min(x2 + w2);
            let iy1 = (y1 + h1).min(y2 + h2);
            let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
            let union = a1 + (w2 * h2).max(1.0) - inter;
            inter / union.max(1e-6) >= iou_thr
        });
        if !dup {
            kept.push(cand);
        }
    }
    kept
}

/// Keep main subjects only: drop background faces narrower than `0.45 * max_width`.
pub fn pick_main_faces(dets: &[FaceDetection]) -> Vec<FaceDetection> {
    let Some(max_w) = dets.iter().map(|d| d.box_px[2]).reduce(f32::max) else {
        return Vec::new();
    };
    dets.iter()
        .copied()
        .filter(|d| d.box_px[2] >= 0.45 * max_w)
        .collect()
}

/// Pure-Rust skin-ellipse connected-component portrait face & 5-point landmark fallback detector.
/// Used automatically when no ONNX Runtime DLL is loaded (zero external dependencies).
pub fn detect_faces_fallback(rgb8: &[u8], w: usize, h: usize) -> Vec<FaceDetection> {
    if w < 24 || h < 24 || rgb8.len() < w * h * 3 {
        return Vec::new();
    }
    let step = (w.max(h) / 160).max(1);
    let sw = (w / step).max(1);
    let sh = (h / step).max(1);
    let mut skin = vec![false; sw * sh];
    for sy in 0..sh {
        let y = (sy * step).min(h - 1);
        for sx in 0..sw {
            let x = (sx * step).min(w - 1);
            let i = (y * w + x) * 3;
            let (r, g, b) = (rgb8[i] as f32, rgb8[i + 1] as f32, rgb8[i + 2] as f32);
            let yv = 0.299 * r + 0.587 * g + 0.114 * b;
            let cr = 128.0 + 0.713 * (r - yv);
            let cb = 128.0 + 0.564 * (b - yv);
            if yv >= 28.0 && (133.0..=178.0).contains(&cr) && (78.0..=132.0).contains(&cb) {
                skin[sy * sw + sx] = true;
            }
        }
    }

    // BFS connected components to find compact skin blobs with portrait-face aspect ratio
    let mut vis = vec![false; sw * sh];
    let mut dets = Vec::new();
    let min_px = ((sw * sh) / 250).max(18);
    let mut queue = Vec::new();

    for sy in 0..sh {
        for sx in 0..sw {
            let start = sy * sw + sx;
            if !skin[start] || vis[start] {
                continue;
            }
            vis[start] = true;
            queue.clear();
            queue.push((sx, sy));
            let (mut x0, mut x1, mut y0, mut y1) = (sx, sx, sy, sy);
            let mut head = 0usize;
            while head < queue.len() {
                let (cx, cy) = queue[head];
                head += 1;
                x0 = x0.min(cx);
                x1 = x1.max(cx);
                y0 = y0.min(cy);
                y1 = y1.max(cy);
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && nx < sw as isize && ny >= 0 && ny < sh as isize {
                        let ni = (ny as usize) * sw + (nx as usize);
                        if skin[ni] && !vis[ni] {
                            vis[ni] = true;
                            queue.push((nx as usize, ny as usize));
                        }
                    }
                }
            }
            if queue.len() < min_px {
                continue;
            }
            let bw = ((x1 - x0 + 1) * step) as f32;
            let bh = ((y1 - y0 + 1) * step) as f32;
            let aspect = bh / bw.max(1.0);
            if !(0.75..=2.1).contains(&aspect) {
                continue;
            }
            let fill = queue.len() as f32 / (((x1 - x0 + 1) * (y1 - y0 + 1)) as f32).max(1.0);
            if fill < 0.42 {
                continue;
            }
            let fx = (x0 * step) as f32;
            let fy = (y0 * step) as f32;
            let fh_head = bh.min(bw * 1.38);
            let box_px = [fx, fy, bw, fh_head];
            let lms: Landmarks5 = [
                [fx + 0.31 * bw, fy + 0.38 * fh_head],
                [fx + 0.69 * bw, fy + 0.38 * fh_head],
                [fx + 0.50 * bw, fy + 0.58 * fh_head],
                [fx + 0.35 * bw, fy + 0.76 * fh_head],
                [fx + 0.65 * bw, fy + 0.76 * fh_head],
            ];
            if verify_face_landmarks(rgb8, w, h, box_px, &lms) {
                dets.push(FaceDetection {
                    box_px,
                    landmarks: lms,
                    score: (0.55 + 0.35 * fill).clamp(0.55, 0.90),
                });
            }
        }
    }

    pick_main_faces(&nms_detections(&dets, 0.42))
}
