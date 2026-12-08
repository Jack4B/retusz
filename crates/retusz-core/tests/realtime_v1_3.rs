//! TDD verification & performance tests for Retusz v1.3 Real-Time Engine optimizations:
//! 1. Parallel L1-cache-friendly `box_filter` matches naive O(N·r) reference to `< 1e-4`
//! 2. `RelightPrepCache` gives exact bit-identical spatial gain parity with uncached path
//! 3. `compute_histogram_rgba_strided` matches full RGB histogram closely
//! 4. `guided_refine_rgb` produces finite bounded `[0, 1]` mattes cleanly & fast
//! Author: Jack4B.

use retusz_core::color::{box_filter, guided_filter, guided_refine_rgb};
use retusz_core::histo::{compute_histogram, compute_histogram_rgba_strided};
use retusz_core::params::Params;
use retusz_core::pipeline::{
    compute_spatial_gain_rgb, compute_spatial_gain_rgb_cached, RelightPrepCache,
};
use std::time::Instant;

fn reflect_coord(i: isize, len: usize) -> usize {
    if i < 0 {
        i.unsigned_abs().min(len - 1)
    } else if (i as usize) < len {
        i as usize
    } else {
        let m = 2 * len - 1;
        let c = (i as usize).min(m);
        (m - c).min(len - 1)
    }
}

fn naive_box_filter(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let ri = r as isize;
    let inv = 1.0 / (2 * r + 1) as f64;
    let mut tmp = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f64;
            for k in -ri..=ri {
                let xx = reflect_coord(x as isize + k, w);
                sum += src[y * w + xx] as f64;
            }
            tmp[y * w + x] = sum * inv;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f64;
            for k in -ri..=ri {
                let yy = reflect_coord(y as isize + k, h);
                sum += tmp[yy * w + x];
            }
            out[y * w + x] = (sum * inv) as f32;
        }
    }
    out
}

fn synthetic_portrait(w: usize, h: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let mut rgb8 = vec![0u8; w * h * 3];
    let mut skin = vec![0.0f32; w * h];
    let mut depth = vec![0.0f32; w * h];
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.45;
    let rx = w as f32 * 0.22;
    let ry = h as f32 * 0.28;
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32 - cx) / rx;
            let dy = (y as f32 - cy) / ry;
            let d2 = dx * dx + dy * dy;
            let idx = y * w + x;
            if d2 < 1.0 {
                let shade = (1.0 - 0.35 * d2).clamp(0.0, 1.0);
                rgb8[idx * 3] = (210.0 * shade) as u8;
                rgb8[idx * 3 + 1] = (158.0 * shade) as u8;
                rgb8[idx * 3 + 2] = (132.0 * shade) as u8;
                skin[idx] = (1.0 - d2).sqrt();
                depth[idx] = 0.65 + 0.35 * (1.0 - d2);
            } else {
                let bg = ((x * 3 + y * 5) % 90 + 30) as u8;
                rgb8[idx * 3] = bg;
                rgb8[idx * 3 + 1] = bg.saturating_add(12);
                rgb8[idx * 3 + 2] = bg.saturating_add(28);
                depth[idx] = 0.15;
            }
        }
    }
    (rgb8, skin, depth)
}

#[test]
fn box_filter_matches_naive_reference_on_nonsquare_radii() {
    let (w, h) = (73, 51);
    let src: Vec<f32> = (0..w * h)
        .map(|i| ((i * 37 + (i / w) * 19) % 251) as f32 / 250.0)
        .collect();
    for r in [0usize, 1, 2, 5, 11, 30] {
        let fast = box_filter(&src, w, h, r);
        let naive = naive_box_filter(&src, w, h, r);
        assert_eq!(fast.len(), naive.len());
        let max_err = fast
            .iter()
            .zip(naive.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "box_filter(r={r}) max_err={max_err} exceeded 1e-4"
        );
    }
}

#[test]
fn guided_filter_and_refine_rgb_are_bounded_and_fast() {
    let (w, h) = (320, 240);
    let (rgb8, skin, _) = synthetic_portrait(w, h);
    let guide: Vec<f32> = rgb8
        .chunks_exact(3)
        .map(|c| (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.0)
        .collect();
    let rgb01: Vec<f32> = rgb8.iter().map(|&v| v as f32 / 255.0).collect();

    let gf = guided_filter(&guide, &skin, w, h, 8, 1e-3);
    assert_eq!(gf.len(), w * h);
    assert!(gf.iter().all(|v| v.is_finite()));

    let t0 = Instant::now();
    let refined = guided_refine_rgb(&rgb01, &skin, w, h, 8, 1e-3);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(refined.len(), w * h);
    assert!(refined.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    assert!(ms < 400.0, "guided_refine_rgb 320x240 took {ms:.1} ms");
}

#[test]
fn relight_prep_cache_matches_uncached_spatial_gain_exactly() {
    let (w, h) = (160, 120);
    let (rgb8, skin, depth) = synthetic_portrait(w, h);
    let faces = [[w as f32 * 0.28, h as f32 * 0.17, w as f32 * 0.72, h as f32 * 0.73]];

    let mut params = Params::default();
    params.plastic = 0.65;
    params.light_x = 0.45;
    params.light_y = -0.30;
    params.bg_exposure = -0.40;
    params.clarity = 0.25;

    let prep = RelightPrepCache::build(&rgb8, w, h, &skin, &faces, &depth);
    let uncached = compute_spatial_gain_rgb(&rgb8, w, h, &skin, &params, &faces, None, Some(&depth));
    let cached = compute_spatial_gain_rgb_cached(
        &rgb8,
        w,
        h,
        &skin,
        &params,
        &faces,
        None,
        Some(&depth),
        Some(&prep),
    );
    assert_eq!(uncached.len(), cached.len());
    let max_diff = uncached
        .iter()
        .zip(cached.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "Cached RelightPrepCache diverged from uncached by {max_diff}"
    );
}

#[test]
fn histogram_rgba_strided_matches_full_rgb_histogram() {
    let (w, h) = (180, 120);
    let (rgb8, _, _) = synthetic_portrait(w, h);
    let mut rgba8 = Vec::with_capacity(w * h * 4);
    for c in rgb8.chunks_exact(3) {
        rgba8.extend_from_slice(&[c[0], c[1], c[2], 255]);
    }
    let h_full = compute_histogram(&rgb8);
    let h_rgba_1 = compute_histogram_rgba_strided(&rgba8, 1);
    let h_rgba_2 = compute_histogram_rgba_strided(&rgba8, 2);

    for i in 0..256 {
        assert!((h_full.l[i] - h_rgba_1.l[i]).abs() < 1e-6);
        assert!((h_full.r[i] - h_rgba_1.r[i]).abs() < 1e-6);
    }
    assert!((h_full.hi_pct - h_rgba_2.hi_pct).abs() < 0.5);
    assert!((h_full.lo_pct - h_rgba_2.lo_pct).abs() < 0.5);
}

#[test]
fn warm_slider_drag_lut_and_plastyka3d_realtime_speed() {
    let (w, h) = (960, 640);
    let (rgb8, skin, depth) = synthetic_portrait(w, h);
    let faces = [[w as f32 * 0.28, h as f32 * 0.17, w as f32 * 0.72, h as f32 * 0.73]];

    let mut params = Params::default();
    params.exposure = 0.25;
    params.contrast = 0.18;
    params.temp = 0.14;
    params.plastic = 0.40;
    params.light_x = 0.35;
    params.bg_exposure = -0.25;

    let t_prep = Instant::now();
    let prep = RelightPrepCache::build(&rgb8, w, h, &skin, &faces, &depth);
    let prep_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

    let t_gain = Instant::now();
    let gain = compute_spatial_gain_rgb_cached(
        &rgb8,
        w,
        h,
        &skin,
        &params,
        &faces,
        None,
        Some(&depth),
        Some(&prep),
    );
    let gain_ms = t_gain.elapsed().as_secs_f64() * 1000.0;

    let t_lut = Instant::now();
    let (lut_bg, _lut_sk) = retusz_core::pipeline::build_studio_luts_grid(&params, None, None, 17);
    let lut_ms = t_lut.elapsed().as_secs_f64() * 1000.0;

    let t_apply = Instant::now();
    let out = lut_bg.apply_rgb8(&rgb8);
    let apply_ms = t_apply.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "[v1.3 benchmark 960x640] cold RelightPrepCache={prep_ms:.1} ms | warm Plastyka3D gain={gain_ms:.1} ms | 17^3 LUT build={lut_ms:.2} ms | LUT apply={apply_ms:.1} ms"
    );
    assert_eq!(gain.len(), w * h * 3);
    assert_eq!(out.len(), w * h * 3);
    assert!(lut_ms < 50.0, "17^3 LUT build took {lut_ms:.1} ms");
}
