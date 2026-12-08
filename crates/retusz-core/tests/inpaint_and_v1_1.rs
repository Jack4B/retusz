//! Retusz v1.1.0 TDD integration tests:
//! - Multi-Scale PatchMatch + Poisson Seamless Content-Aware Object Removal (Brush, Lasso, Rect)
//! - Zero boundary seam, untouched exterior pixels, 8-bit vs 16-bit parity (ΔE₀₀ < 1.0)
//! - 4-corner ColorChecker 24 quad sampling + pipeline LUT composition
//! - Selective CopyGroups & sidecar JSON roundtrip
//! Author: Jack4B.

use retusz_core::color::{delta_e2000, rgb01_to_lab};
use retusz_core::colorchecker::{calibrate_from_quad, CC24_SRGB};
use retusz_core::inpaint::{
    apply_object_removals_u16, apply_object_removals_u8, InpaintMode, ObjectRemovalOp, ObjectShape,
};
use retusz_core::params::{CopyGroups, Params};
use retusz_core::pipeline::{render_photo_cpu_ex, render_photo_u16};

fn mean_de00_u8_u16(a8: &[u8], b16: &[u16]) -> f64 {
    let n = a8.len() / 3;
    let mut sum = 0.0f64;
    for i in 0..n {
        let la = rgb01_to_lab([
            a8[i * 3] as f32 / 255.0,
            a8[i * 3 + 1] as f32 / 255.0,
            a8[i * 3 + 2] as f32 / 255.0,
        ]);
        let lb = rgb01_to_lab([
            b16[i * 3] as f32 / 65535.0,
            b16[i * 3 + 1] as f32 / 65535.0,
            b16[i * 3 + 2] as f32 / 65535.0,
        ]);
        sum += delta_e2000(
            [la[0] as f64, la[1] as f64, la[2] as f64],
            [lb[0] as f64, lb[1] as f64, lb[2] as f64],
        );
    }
    sum / n.max(1) as f64
}

#[test]
fn test_content_aware_object_removal_erases_distraction_and_preserves_backdrop() {
    let (w, h) = (180usize, 140usize);
    // Smooth studio gradient backdrop with subtle vertical fabric weave
    let mut clean_bg = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let gx = x as f32 / w as f32;
            let gy = y as f32 / h as f32;
            let weave = if (x % 6) < 3 { 4.0 } else { -4.0 };
            let r = (72.0 + 48.0 * gx + 22.0 * gy + weave).clamp(0.0, 255.0) as u8;
            let g = (84.0 + 42.0 * gx + 20.0 * gy + weave).clamp(0.0, 255.0) as u8;
            let b = (102.0 + 36.0 * gx + 18.0 * gy + weave).clamp(0.0, 255.0) as u8;
            let i = (y * w + x) * 3;
            clean_bg[i] = r;
            clean_bg[i + 1] = g;
            clean_bg[i + 2] = b;
        }
    }

    // Place a glaring bright red distracting object in the center [76..104, 56..84]
    let mut with_obj = clean_bg.clone();
    for y in 56..84 {
        for x in 76..104 {
            let i = (y * w + x) * 3;
            with_obj[i] = 240;
            with_obj[i + 1] = 30;
            with_obj[i + 2] = 25;
        }
    }

    // 1. PatchMatch + Poisson seamless removal via Rect selection
    let op_rect = ObjectRemovalOp {
        shapes: vec![ObjectShape::Rect {
            x0: 76.0 / w as f32,
            y0: 56.0 / h as f32,
            x1: 104.0 / w as f32,
            y1: 84.0 / h as f32,
        }],
        mode: InpaintMode::PatchMatch,
        dilate_px: 4.0,
        seed: 1,
    };
    let out_pm = apply_object_removals_u8(&with_obj, w, h, &[op_rect.clone()]);

    // Verify red object is completely gone and backdrop gradient recovered accurately
    let mut err_sum = 0.0f64;
    let mut cnt = 0usize;
    for y in 56..84 {
        for x in 76..104 {
            let i = (y * w + x) * 3;
            let dr = (out_pm[i] as f64 - clean_bg[i] as f64).abs();
            let dg = (out_pm[i + 1] as f64 - clean_bg[i + 1] as f64).abs();
            let db = (out_pm[i + 2] as f64 - clean_bg[i + 2] as f64).abs();
            err_sum += (dr + dg + db) / 3.0;
            cnt += 1;
            assert!(
                (out_pm[i] as i32 - out_pm[i + 1] as i32) < 18,
                "red artifact remained at ({x},{y}): {:?}",
                &out_pm[i..i + 3]
            );
        }
    }
    let mae = err_sum / cnt as f64;
    assert!(mae < 8.0, "PatchMatch + Poisson MAE too high: {mae:.2}");

    // Verify exterior pixels far from mask are 100% untouched
    for y in 0..20 {
        for x in 0..20 {
            let i = (y * w + x) * 3;
            assert_eq!(&out_pm[i..i + 3], &with_obj[i..i + 3]);
        }
    }

    // 2. Lasso & Brush selections + Smooth & Fast modes
    let op_lasso = ObjectRemovalOp {
        shapes: vec![ObjectShape::Lasso {
            points: vec![[0.41, 0.39], [0.59, 0.39], [0.59, 0.61], [0.41, 0.61]],
        }],
        mode: InpaintMode::Smooth,
        dilate_px: 3.0,
        seed: 2,
    };
    let out_smooth = apply_object_removals_u8(&with_obj, w, h, &[op_lasso]);
    let ci = (70 * w + 90) * 3;
    assert!((out_smooth[ci] as i32 - clean_bg[ci] as i32).abs() < 12);

    let op_brush = ObjectRemovalOp {
        shapes: vec![ObjectShape::Brush {
            size: 0.12,
            points: vec![[0.44, 0.50], [0.56, 0.50]],
        }],
        mode: InpaintMode::Fast,
        dilate_px: 2.0,
        seed: 3,
    };
    let out_fast = apply_object_removals_u8(&with_obj, w, h, &[op_brush]);
    assert!((out_fast[ci] as i32 - clean_bg[ci] as i32).abs() < 20);

    // 3. True 16-bit parity vs 8-bit preview
    let with_obj16: Vec<u16> = with_obj.iter().map(|&v| (v as u16) * 257).collect();
    let out16 = apply_object_removals_u16(&with_obj16, w, h, &[op_rect]);
    let de = mean_de00_u8_u16(&out_pm, &out16);
    assert!(de < 0.6, "8-bit vs 16-bit object removal ΔE₀₀ = {de:.3}");
}

#[test]
fn test_colorchecker_quad_calibration_and_pipeline_parity() {
    let (w, h) = (240usize, 160usize);
    // Render a ColorChecker 24 inside [0.1..0.9, 0.1..0.9] with a strong greenish-cool colour cast
    let mut img = vec![40u8; w * h * 3];
    for row in 0..4 {
        for col in 0..6 {
            let p = CC24_SRGB[row * 6 + col];
            // Apply simulated camera cast: -12% R, +8% G, +14% B
            let cr = ((p[0] as f32) * 0.88).clamp(0.0, 255.0) as u8;
            let cg = ((p[1] as f32) * 1.08).clamp(0.0, 255.0) as u8;
            let cb = ((p[2] as f32) * 1.14).clamp(0.0, 255.0) as u8;
            let x0 = ((0.1 + 0.8 * (col as f32 / 6.0)) * w as f32) as usize;
            let x1 = ((0.1 + 0.8 * ((col + 1) as f32 / 6.0)) * w as f32) as usize;
            let y0 = ((0.1 + 0.8 * (row as f32 / 4.0)) * h as f32) as usize;
            let y1 = ((0.1 + 0.8 * ((row + 1) as f32 / 4.0)) * h as f32) as usize;
            for y in y0..y1.min(h) {
                for x in x0..x1.min(w) {
                    let i = (y * w + x) * 3;
                    img[i] = cr;
                    img[i + 1] = cg;
                    img[i + 2] = cb;
                }
            }
        }
    }

    let cal = calibrate_from_quad(&img, w, h, [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]);
    assert!(
        cal.report.de00_before > 4.0,
        "expected cast ΔE before > 4, got {}",
        cal.report.de00_before
    );
    assert!(
        cal.report.de00_after < 1.5,
        "expected calibrated ΔE after < 1.5, got {}",
        cal.report.de00_after
    );

    // Wire calibration into Params + ObjectRemovalOp and verify 8-bit preview vs 16-bit export ΔE < 1.0
    let mut params = Params::clean_original(None);
    params.cc_measured = Some(cal.measured_srgb);
    params.exposure = 0.12;
    params.object_removals.push(ObjectRemovalOp {
        shapes: vec![ObjectShape::Rect { x0: 0.45, y0: 0.45, x1: 0.55, y1: 0.55 }],
        mode: InpaintMode::PatchMatch,
        dilate_px: 2.0,
        seed: 1,
    });
    let (out8, _, _) = render_photo_cpu_ex(&img, w, h, &params, &[], None, None, None);
    let img16: Vec<u16> = img.iter().map(|&v| (v as u16) * 257).collect();
    let (out16, _, _) = render_photo_u16(&img16, w, h, &params, &[], None, None, None);
    let de = mean_de00_u8_u16(&out8, &out16);
    assert!(de < 1.0, "Preview 8-bit vs Export 16-bit ΔE₀₀ = {de:.3}");
}

#[test]
fn test_selective_copy_groups_and_sidecar_roundtrip() {
    let mut src = Params::default();
    src.exposure = 0.65;
    src.temp = 0.25;
    src.shadow_tone = -0.3;
    src.db = 0.72;
    src.grain = 0.22;
    src.crop = Some([0.1, 0.1, 0.9, 0.9]);
    src.object_removals.push(ObjectRemovalOp {
        shapes: vec![ObjectShape::Rect { x0: 0.2, y0: 0.2, x1: 0.3, y1: 0.3 }],
        mode: InpaintMode::PatchMatch,
        dilate_px: 4.0,
        seed: 5,
    });

    let mut dst = Params::clean_original(None);
    dst.exposure = -0.4;
    dst.copy_groups_from(
        &src,
        CopyGroups {
            tone_wb: false,
            color_hsl_grading: true,
            portrait_3d: false,
            detail: true,
            reference_cc: false,
            crop: false,
        },
    );
    assert_eq!(dst.exposure, -0.4); // tone_wb untouched
    assert_eq!(dst.shadow_tone, -0.3); // color copied
    assert_eq!(dst.db, 0.0); // portrait_3d untouched
    assert_eq!(dst.grain, 0.22); // detail copied
    assert!(dst.object_removals.is_empty()); // per-photo object removals never overwritten!

    let json = serde_json::to_string(&src).unwrap();
    let back: Params = serde_json::from_str(&json).unwrap();
    assert_eq!(back.object_removals.len(), 1);
    assert_eq!(back.object_removals[0].seed, 5);
}

#[test]
fn test_python_v094_database_and_reference_compatibility() {
    let dir = std::env::temp_dir().join(format!("retusz_pydb_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let dir = retusz_core::settings::canonical_clean(&dir);

    // 1. Exact Python v0.9.4 settings.json format (with string export.sharpen, export.profile, format="png")
    let py_settings = r#"{
      "jpg_quality": 96,
      "output_subfolder": "Retusz",
      "preview_side": 1600,
      "device": "ocl",
      "raw_profile": "studio",
      "window_mode": "maximized",
      "last_folder": "/tmp/sesja_slubna",
      "recent_folders": ["/tmp/sesja_slubna", "/tmp/portrety"],
      "export": {
        "format": "png",
        "quality": 96,
        "subsampling": "4:4:4",
        "profile": "p3",
        "sharpen": "screen",
        "long_edge": 2048
      }
    }"#;
    let s = retusz_core::settings::Settings::from_json_str_tolerant(py_settings);
    assert_eq!(s.last_folder, "/tmp/sesja_slubna");
    assert_eq!(s.recent_folders.len(), 2);
    assert_eq!(s.device, "hybrid"); // legacy "ocl" maps cleanly to Intel-iGPU-friendly Hybrid CPU+GPU
    assert_eq!(s.raw_profile, "studio");
    assert_eq!(s.export.color_space, "p3");
    assert_eq!(s.export.long_edge, 2048);

    // 2. Exact Python v0.9.4 retusz-seria.json + per-photo *.retusz.json with individual references & __none__
    let ref_ser = dir.join("wzorzec_seria.jpg");
    let ref_ind = dir.join("wzorzec_cieply.jpg");
    let p1 = dir.join("foto_01.jpg");
    let p2 = dir.join("foto_02.jpg");
    let p3 = dir.join("foto_03.jpg");
    for f in [&ref_ser, &ref_ind, &p1, &p2, &p3] {
        std::fs::write(f, b"stub").unwrap();
    }
    let py_series = r#"{
      "version": 1,
      "app": "Retusz",
      "reference": "wzorzec_seria.jpg",
      "ref_colorchecker": false,
      "reference_bank": ["wzorzec_seria.jpg", "wzorzec_cieply.jpg"],
      "params": {
        "exposure": 0.25,
        "db": 0.35,
        "crop": null,
        "light_angle": null,
        "hsl_hue": [0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
      }
    }"#;
    std::fs::write(dir.join("retusz-seria.json"), py_series).unwrap();

    // foto_02 has individual reference wzorzec_cieply.jpg; foto_03 has "__none__" (standalone)
    let py_ov2 = r#"{
      "version": 1, "app": "Retusz", "photo": "foto_02.jpg",
      "params": { "exposure": 0.5, "reference_path": "wzorzec_cieply.jpg", "rating": 4, "flag": 1 }
    }"#;
    let py_ov3 = r#"{
      "version": 1, "app": "Retusz", "photo": "foto_03.jpg",
      "params": { "exposure": -0.2, "reference_path": "__none__", "rating": null, "flag": 0 }
    }"#;
    std::fs::write(dir.join("foto_02.jpg.retusz.json"), py_ov2).unwrap();
    std::fs::write(dir.join("foto_03.jpg.retusz.json"), py_ov3).unwrap();

    let ser = retusz_core::sidecar::Series::load(&dir);
    assert_eq!(ser.reference.as_deref(), Some(ref_ser.as_path()));
    assert_eq!(ser.reference_bank.len(), 2);
    assert!((ser.params.exposure - 0.25).abs() < 1e-4);

    // Verify effective reference resolution for all 3 photos!
    let (r1, _) = ser.effective_reference_for(&p1, None);
    let (r2, _) = ser.effective_reference_for(&p2, None);
    let (r3, _) = ser.effective_reference_for(&p3, None);
    assert_eq!(r1.as_deref(), Some(ref_ser.as_path()));
    assert_eq!(r2.as_deref(), Some(ref_ind.as_path()));
    assert_eq!(r3, None);
    assert_eq!(ser.params_for(&p2).rating, 4);
    assert_eq!(ser.params_for(&p3).rating, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

