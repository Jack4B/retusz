//! 4-channel Photographic Tone Curve (`RGB`, `R`, `G`, `B`) using Fritsch–Carlson (1980)
//! monotone cubic Hermite splines (zero overshoot, zero solarization artifacts).
//! Baked into 256-entry tables and folded directly into the 3D LUT for 0 ms per-pixel runtime cost.
//! Author: Jack4B.

use serde::{Deserialize, Serialize};

fn default_curve_pts() -> Vec<[f32; 2]> {
    vec![[0.0, 0.0], [1.0, 1.0]]
}

/// 4-channel parametric control-point tone curve (`RGB` master + per-channel `R`, `G`, `B`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToneCurve {
    #[serde(default = "default_curve_pts")]
    pub rgb: Vec<[f32; 2]>,
    #[serde(default = "default_curve_pts")]
    pub r: Vec<[f32; 2]>,
    #[serde(default = "default_curve_pts")]
    pub g: Vec<[f32; 2]>,
    #[serde(default = "default_curve_pts")]
    pub b: Vec<[f32; 2]>,
}

impl Default for ToneCurve {
    fn default() -> Self {
        Self {
            rgb: default_curve_pts(),
            r: default_curve_pts(),
            g: default_curve_pts(),
            b: default_curve_pts(),
        }
    }
}

/// Precomputed 256-sample lookup tables for ultra-fast evaluation during 3D LUT baking.
#[derive(Debug, Clone)]
pub struct BakedCurve {
    pub rgb: [f32; 256],
    pub r: [f32; 256],
    pub g: [f32; 256],
    pub b: [f32; 256],
    pub identity: bool,
}

/// Clean, sort, clamp, and deduplicate control points for monotone spline interpolation.
pub fn sanitize_points(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if pts.is_empty() {
        return default_curve_pts();
    }
    let mut v: Vec<[f32; 2]> = pts
        .iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)])
        .collect();
    if v.is_empty() {
        return default_curve_pts();
    }
    v.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    let mut dedup: Vec<[f32; 2]> = Vec::with_capacity(v.len());
    for p in v {
        if let Some(last) = dedup.last_mut() {
            if (p[0] - last[0]).abs() < 0.004 {
                *last = p;
                continue;
            }
        }
        dedup.push(p);
    }
    if dedup.len() == 1 {
        let y = dedup[0][1];
        return vec![[0.0, y], [1.0, y]];
    }
    dedup
}

/// Fritsch–Carlson (1980) monotone piecewise cubic Hermite tangents.
fn compute_tangents(pts: &[[f32; 2]]) -> Vec<f32> {
    let n = pts.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut h = vec![0.0f32; n - 1];
    let mut delta = vec![0.0f32; n - 1];
    for k in 0..n - 1 {
        h[k] = (pts[k + 1][0] - pts[k][0]).max(1e-6);
        delta[k] = (pts[k + 1][1] - pts[k][1]) / h[k];
    }
    let mut m = vec![0.0f32; n];
    m[0] = delta[0];
    m[n - 1] = delta[n - 2];
    for k in 1..n - 1 {
        if delta[k - 1] * delta[k] <= 0.0 {
            m[k] = 0.0;
        } else {
            m[k] = 0.5 * (delta[k - 1] + delta[k]);
        }
    }
    // Fritsch–Carlson monotonicity condition: alpha^2 + beta^2 <= 9
    for k in 0..n - 1 {
        if delta[k].abs() < 1e-7 {
            m[k] = 0.0;
            m[k + 1] = 0.0;
        } else {
            let alpha = m[k] / delta[k];
            let beta = m[k + 1] / delta[k];
            let sq = alpha * alpha + beta * beta;
            if sq > 9.0 {
                let tau = 3.0 / sq.sqrt();
                m[k] = tau * alpha * delta[k];
                m[k + 1] = tau * beta * delta[k];
            }
        }
    }
    m
}

/// Evaluate a single curve channel at `x` in `[0, 1]` using Fritsch–Carlson monotone cubic spline.
pub fn eval_spline(pts: &[[f32; 2]], x: f32) -> f32 {
    let clean = sanitize_points(pts);
    let m = compute_tangents(&clean);
    eval_spline_prepared(&clean, &m, x)
}

#[inline]
fn eval_spline_prepared(pts: &[[f32; 2]], m: &[f32], x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= pts[0][0] {
        return pts[0][1].clamp(0.0, 1.0);
    }
    let last = pts.len() - 1;
    if x >= pts[last][0] {
        return pts[last][1].clamp(0.0, 1.0);
    }
    let mut k = 0usize;
    for i in 0..last {
        if x <= pts[i + 1][0] {
            k = i;
            break;
        }
    }
    let dx = (pts[k + 1][0] - pts[k][0]).max(1e-6);
    let t = ((x - pts[k][0]) / dx).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    (h00 * pts[k][1] + h10 * dx * m[k] + h01 * pts[k + 1][1] + h11 * dx * m[k + 1]).clamp(0.0, 1.0)
}

/// Bake a single curve channel into a 256-entry `[0..1]` table.
pub fn bake_channel(pts: &[[f32; 2]]) -> [f32; 256] {
    let clean = sanitize_points(pts);
    let m = compute_tangents(&clean);
    let mut table = [0.0f32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let x = i as f32 / 255.0;
        *slot = eval_spline_prepared(&clean, &m, x);
    }
    table
}

fn channel_is_identity(pts: &[[f32; 2]]) -> bool {
    let clean = sanitize_points(pts);
    clean.iter().all(|p| (p[1] - p[0]).abs() < 1e-4)
}

fn scale_channel_deviation(pts: &[[f32; 2]], amount: f32) -> Vec<[f32; 2]> {
    let clean = sanitize_points(pts);
    if amount <= 1e-4 {
        return default_curve_pts();
    }
    if (amount - 1.0).abs() <= 1e-4 {
        return clean;
    }
    clean
        .into_iter()
        .map(|[x, y]| [x, (x + (y - x) * amount).clamp(0.0, 1.0)])
        .collect()
}

impl ToneCurve {
    pub fn is_identity(&self) -> bool {
        channel_is_identity(&self.rgb)
            && channel_is_identity(&self.r)
            && channel_is_identity(&self.g)
            && channel_is_identity(&self.b)
    }

    pub fn channel(&self, idx: usize) -> &Vec<[f32; 2]> {
        match idx {
            1 => &self.r,
            2 => &self.g,
            3 => &self.b,
            _ => &self.rgb,
        }
    }

    pub fn channel_mut(&mut self, idx: usize) -> &mut Vec<[f32; 2]> {
        match idx {
            1 => &mut self.r,
            2 => &mut self.g,
            3 => &mut self.b,
            _ => &mut self.rgb,
        }
    }

    pub fn reset_channel(&mut self, idx: usize) {
        *self.channel_mut(idx) = default_curve_pts();
    }

    /// Scale all 4 channels' deviation from the diagonal by `amount` (e.g. `0.0..=1.5` for Preset Strength).
    pub fn scaled(&self, amount: f32) -> Self {
        Self {
            rgb: scale_channel_deviation(&self.rgb, amount),
            r: scale_channel_deviation(&self.r, amount),
            g: scale_channel_deviation(&self.g, amount),
            b: scale_channel_deviation(&self.b, amount),
        }
    }

    /// Bake all 4 channels into 256-sample tables for fast 3D LUT folding.
    pub fn bake(&self) -> BakedCurve {
        let identity = self.is_identity();
        if identity {
            let mut lin = [0.0f32; 256];
            for (i, v) in lin.iter_mut().enumerate() {
                *v = i as f32 / 255.0;
            }
            return BakedCurve {
                rgb: lin,
                r: lin,
                g: lin,
                b: lin,
                identity: true,
            };
        }
        BakedCurve {
            rgb: bake_channel(&self.rgb),
            r: bake_channel(&self.r),
            g: bake_channel(&self.g),
            b: bake_channel(&self.b),
            identity: false,
        }
    }
}

impl BakedCurve {
    #[inline]
    fn sample(table: &[f32; 256], x: f32) -> f32 {
        let f = x.clamp(0.0, 1.0) * 255.0;
        let i0 = (f.floor() as usize).min(254);
        let frac = f - i0 as f32;
        table[i0] + frac * (table[i0 + 1] - table[i0])
    }

    /// Apply master `RGB` curve followed by per-channel `R`, `G`, `B` curves in sRGB `[0..1]`.
    #[inline]
    pub fn apply_rgb(&self, srgb: [f32; 3]) -> [f32; 3] {
        if self.identity {
            return srgb;
        }
        let mr = Self::sample(&self.rgb, srgb[0]);
        let mg = Self::sample(&self.rgb, srgb[1]);
        let mb = Self::sample(&self.rgb, srgb[2]);
        [
            Self::sample(&self.r, mr),
            Self::sample(&self.g, mg),
            Self::sample(&self.b, mb),
        ]
    }
}

/// Built-in quick curve presets for the interactive Tone Curve editor.
pub fn curve_preset_points(id: &str) -> Vec<[f32; 2]> {
    match id {
        "lekkie_s" => vec![[0.0, 0.0], [0.25, 0.21], [0.75, 0.79], [1.0, 1.0]],
        "sredni_kontrast" => vec![[0.0, 0.0], [0.22, 0.17], [0.50, 0.50], [0.78, 0.84], [1.0, 1.0]],
        "matowy" => vec![[0.0, 0.065], [0.18, 0.155], [0.50, 0.51], [0.82, 0.84], [1.0, 0.96]],
        "mocne_s" => vec![[0.0, 0.0], [0.20, 0.12], [0.50, 0.50], [0.80, 0.89], [1.0, 1.0]],
        _ => default_curve_pts(),
    }
}
