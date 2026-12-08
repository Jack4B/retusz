//! Integration & parity tests for Retusz v1.2.0 Darkroom Pro engine:
//! - 4-channel Fritsch–Carlson ToneCurve (monotonicity, matte blacks, LUT folding)
//! - Native `.cube` 3D LUT parser & tetrahedral blending
//! - Non-destructive Local Adjustment Masks (`Linear` + `Radial` + `invert`) with 8-bit/16-bit ΔE₀₀ < 1 parity
//! - Lens Optics (distortion, lateral CA, defringing, lossless rotate_90 / flip)
//! - 17 Built-in Presets (including `Ciepły złoty`, `Filmowy miękki`) + `apply_with_amount` + Python preset compat
//! Author: Jack4B.

use retusz_core::color::{delta_e2000, rgb01_to_lab};
use retusz_core::cube_lut::CubeLut;
use retusz_core::curve::{curve_preset_points, eval_spline, ToneCurve};
use retusz_core::inpaint::ObjectRemovalOp;
use retusz_core::masks::{LocalMask, MaskKind};
use retusz_core::params::{builtin_presets, Params, Preset};
use retusz_core::pipeline::{render_photo_cpu, render_photo_u16};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

fn mean_de00_u8_vs_u16(rgb8: &[u8], rgb16: &[u16]) -> f64 {
    assert_eq!(rgb8.len(), rgb16.len());
    let n = rgb8.len() / 3;
    let mut sum = 0.0f64;
    for i in 0..n {
        let l1 = rgb01_to_lab([
            rgb8[i * 3] as f32 / 255.0,
            rgb8[i * 3 + 1] as f32 / 255.0,
            rgb8[i * 3 + 2] as f32 / 255.0,
        ]);
        let l2 = rgb01_to_lab([
            rgb16[i * 3] as f32 / 65535.0,
            rgb16[i * 3 + 1] as f32 / 65535.0,
            rgb16[i * 3 + 2] as f32 / 65535.0,
        ]);
        sum += delta_e2000(
            [l1[0] as f64, l1[1] as f64, l1[2] as f64],
            [l2[0] as f64, l2[1] as f64, l2[2] as f64],
        );
    }
    sum / n.max(1) as f64
}

fn synthetic_frame(w: usize, h: usize) -> (Vec<u8>, Vec<u16>) {
    let mut u8s = vec![0u8; w * h * 3];
    let mut u16s = vec![0u16; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / (w - 1).max(1) as f32;
            let fy = y as f32 / (h - 1).max(1) as f32;
            let r = (0.18 + 0.65 * fx).clamp(0.0, 1.0);
            let g = (0.20 + 0.55 * fy).clamp(0.0, 1.0);
            let b = (0.25 + 0.50 * (1.0 - fx * 0.5)).clamp(0.0, 1.0);
            let i = (y * w + x) * 3;
            u8s[i] = (r * 255.0 + 0.5) as u8;
            u8s[i + 1] = (g * 255.0 + 0.5) as u8;
            u8s[i + 2] = (b * 255.0 + 0.5) as u8;
            u16s[i] = u8s[i] as u16 * 257;
            u16s[i + 1] = u8s[i + 1] as u16 * 257;
            u16s[i + 2] = u8s[i + 2] as u16 * 257;
        }
    }
    (u8s, u16s)
}

#[test]
fn test_tone_curve_fritsch_carlson_monotone_and_matte_fade() {
    let s_pts = curve_preset_points("mocne_s");
    // Monotonicity check: Fritsch–Carlson spline must never decrease on monotonically increasing points
    let mut prev = 0.0f32;
    for i in 0..=200 {
        let x = i as f32 / 200.0;
        let y = eval_spline(&s_pts, x);
        assert!(y >= prev - 1e-5, "non-monotone at x={x}: {y} < {prev}");
        prev = y;
    }
    // Matte film curve lifts pure black (0.0 -> ~0.065) and softens pure white (1.0 -> ~0.96)
    let mut curve = ToneCurve::default();
    curve.rgb = curve_preset_points("matowy");
    assert!(!curve.is_identity());
    let baked = curve.bake();
    let black_out = baked.apply_rgb([0.0, 0.0, 0.0]);
    let white_out = baked.apply_rgb([1.0, 1.0, 1.0]);
    assert!(black_out[0] > 0.05 && black_out[0] < 0.09, "black = {}", black_out[0]);
    assert!(white_out[0] > 0.93 && white_out[0] < 0.98, "white = {}", white_out[0]);

    // Scaling by 0.0 returns identity
    assert!(curve.scaled(0.0).is_identity());
}

#[test]
fn test_cube_3d_lut_parser_ordering_and_pipeline_folding() {
    // Construct a valid 3x3x3 .cube LUT where R varies fastest and shifts red slightly warmer (+0.08)
    let mut text = String::from("# Synthetic studio test LUT\nTITLE \"Warm Test\"\nLUT_3D_SIZE 3\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n");
    for ib in 0..3 {
        for ig in 0..3 {
            for ir in 0..3 {
                let r = (ir as f32 / 2.0 + 0.08).min(1.0);
                let g = ig as f32 / 2.0;
                let b = (ib as f32 / 2.0 * 0.90).clamp(0.0, 1.0);
                text.push_str(&format!("{r:.5} {g:.5} {b:.5}\n"));
            }
        }
    }
    let cube = CubeLut::parse_str(&text).expect("parse .cube");
    assert_eq!(cube.title.as_deref(), Some("Warm Test"));
    assert_eq!(cube.lut.n, 3);
    // Pure blue [0, 0, 1] -> [0.08, 0.0, 0.90] verifies R-fastest axis mapping!
    let out_b = cube.sample_blended([0.0, 0.0, 1.0], 1.0);
    assert!((out_b[0] - 0.08).abs() < 1e-4, "r={}", out_b[0]);
    assert!(out_b[1].abs() < 1e-4, "g={}", out_b[1]);
    assert!((out_b[2] - 0.90).abs() < 1e-4, "b={}", out_b[2]);
    // Half strength blend
    let out_half = cube.sample_blended([0.0, 0.0, 1.0], 0.5);
    assert!((out_half[2] - 0.95).abs() < 1e-4, "half b={}", out_half[2]);

    // Save to temp file and verify end-to-end 8-bit & 16-bit pipeline folding parity
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let cube_path = std::env::temp_dir().join(format!("retusz_test_v12_{stamp}.cube"));
    fs::write(&cube_path, &text).unwrap();

    let (u8s, u16s) = synthetic_frame(48, 36);
    let mut p = Params::clean_original(None);
    p.cube_lut_path = Some(cube_path.to_string_lossy().into_owned());
    p.cube_lut_strength = 0.75;
    p.curve.rgb = curve_preset_points("lekkie_s");

    let (o8, _, _) = render_photo_cpu(&u8s, 48, 36, &p, &[], None, None);
    let (o16, _, _) = render_photo_u16(&u16s, 48, 36, &p, &[], None, None, None);
    let de = mean_de00_u8_vs_u16(&o8, &o16);
    assert!(de < 0.35, "8-bit vs 16-bit curve+cube LUT ΔE₀₀ = {de}");

    let _ = fs::remove_file(&cube_path);
}

#[test]
fn test_local_masks_linear_and_radial_and_16bit_parity() {
    let (w, h) = (64usize, 48usize);
    let (u8s, u16s) = synthetic_frame(w, h);
    let mut p = Params::clean_original(None);
    p.local_masks = vec![
        LocalMask {
            name: "Niebo (gradient)".to_string(),
            enabled: true,
            shape: MaskKind::Linear {
                x0: 0.5,
                y0: 0.0,
                x1: 0.5,
                y1: 0.5,
            },
            exposure: -0.8,
            contrast: 0.15,
            highlights: -0.25,
            shadows: 0.0,
            temp: -0.12,
            tint: 0.0,
            saturation: 0.15,
        },
        LocalMask {
            name: "Portret (radialna)".to_string(),
            enabled: true,
            shape: MaskKind::Radial {
                cx: 0.5,
                cy: 0.75,
                rx: 0.25,
                ry: 0.20,
                feather: 0.5,
                invert: false,
            },
            exposure: 0.6,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.2,
            temp: 0.10,
            tint: 0.0,
            saturation: 0.0,
        },
    ];

    let (o8, _, _) = render_photo_cpu(&u8s, w, h, &p, &[], None, None);
    let (o16, _, _) = render_photo_u16(&u16s, w, h, &p, &[], None, None, None);

    // Top row should be darkened by linear sky gradient
    let top_idx = (2 * w + 32) * 3;
    assert!(o8[top_idx] < u8s[top_idx].saturating_sub(15));
    // Bottom-center radial spotlight should be brightened
    let spot_idx = (36 * w + 32) * 3;
    assert!(o8[spot_idx] > u8s[spot_idx] + 15);
    // Exact 8-bit vs 16-bit parity (ΔE₀₀ < 0.5)
    let de = mean_de00_u8_vs_u16(&o8, &o16);
    assert!(de < 0.45, "LocalMask 8-bit vs 16-bit ΔE₀₀ = {de}");
}

#[test]
fn test_lens_optics_rotate_flip_distortion_and_16bit_parity() {
    let (w, h) = (64usize, 40usize);
    let (u8s, u16s) = synthetic_frame(w, h);
    let mut p = Params::clean_original(None);
    p.rotate_90 = 1; // 90° CW -> swaps 64x40 into 40x64
    p.flip_h = true;
    p.lens_distortion = -0.18;
    p.lens_ca_red = 0.25;
    p.lens_ca_blue = -0.20;
    p.lens_defringe = 0.5;

    let (o8, nw8, nh8) = render_photo_cpu(&u8s, w, h, &p, &[], None, None);
    let (o16, nw16, nh16) = render_photo_u16(&u16s, w, h, &p, &[], None, None, None);
    assert_eq!((nw8, nh8), (40, 64));
    assert_eq!((nw16, nh16), (40, 64));
    let de = mean_de00_u8_vs_u16(&o8, &o16);
    assert!(de < 0.45, "Optics 8-bit vs 16-bit ΔE₀₀ = {de}");
}

#[test]
fn test_presets_17_restored_apply_with_amount_and_python_compat() {
    let list = builtin_presets();
    assert!(list.len() >= 17, "expected >= 17 presets, got {}", list.len());
    // Must contain the user's requested favorites verbatim!
    assert!(list.iter().any(|p| p.name == "Ciepły złoty"));
    assert!(list.iter().any(|p| p.name == "Filmowy miękki"));
    assert!(list.iter().any(|p| p.name == "Portret naturalny"));
    assert!(list.iter().any(|p| p.name == "High-Key (jasny)"));
    assert!(list.iter().any(|p| p.name == "Studyjny kontrast 3D"));
    assert!(list.iter().any(|p| p.name == "B&W Klasyczny"));

    // Verify apply_with_amount preserves ALL per-photo edits (object_removals, local_masks, rating, flag, reference_path, rotate_90)
    let mut cur = Params::default();
    cur.rating = 5;
    cur.flag = 1;
    cur.rotate_90 = 2;
    cur.reference_path = Some("wzorzec.jpg".to_string());
    cur.local_masks.push(LocalMask::new_radial("Twarz"));
    cur.object_removals.push(ObjectRemovalOp {
        shapes: vec![retusz_core::inpaint::ObjectShape::Brush {
            size: 0.04,
            points: vec![[0.2, 0.3], [0.22, 0.31]],
        }],
        mode: retusz_core::inpaint::InpaintMode::PatchMatch,
        dilate_px: 4.0,
        seed: 1,
    });

    let golden = list.iter().find(|p| p.name == "Ciepły złoty").unwrap();
    let half = golden.apply_with_amount(&cur, 0.5);
    assert_eq!(half.rating, 5);
    assert_eq!(half.flag, 1);
    assert_eq!(half.rotate_90, 2);
    assert_eq!(half.reference_path.as_deref(), Some("wzorzec.jpg"));
    assert_eq!(half.local_masks.len(), 1);
    assert_eq!(half.object_removals.len(), 1);
    assert!((half.temp - golden.params.temp * 0.5).abs() < 1e-5);

    // Tolerant Python v0.9.x preset JSON loader (`values` + `null` fields)
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let pfile = std::env::temp_dir().join(format!("retusz_legacy_preset_{stamp}.retusz-preset.json"));
    let legacy_json = r#"{
        "name": "Mój Złoty z 0.9",
        "category": "Własne",
        "values": {
            "exposure": 0.25,
            "temp": 0.22,
            "crop": null,
            "strokes": null,
            "rating": null
        }
    }"#;
    fs::write(&pfile, legacy_json).unwrap();
    let loaded = Preset::load_from_file(&pfile).expect("load legacy Python preset");
    assert_eq!(loaded.name, "Mój Złoty z 0.9");
    assert!((loaded.params.exposure - 0.25).abs() < 1e-5);
    assert!((loaded.params.temp - 0.22).abs() < 1e-5);
    let _ = fs::remove_file(&pfile);
}
