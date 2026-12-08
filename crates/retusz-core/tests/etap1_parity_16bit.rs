//! Etap 1 TDD Integration Suite for Retusz 1.0 Native Rust Core (`retusz-core`):
//! - Params v1.0 schema compatibility (`under_eye`, `grain`, `strokes`, `heal_strokes`, `mask_strokes`, `clean_original`)
//! - Series & sidecar per-photo isolation (`flag`, `rating`, `heal_strokes`, `mask_strokes`, `strokes`, `crop`, `angle`)
//! - Settings persistence & recent folders
//! - Fused OKLab chain (`brightness`, `dehaze`, 8-ch OKLCh HSL, 3-way Grading, `skin_fill`, `skin_cast`/`skin_hue`)
//! - Auto Ton AI v2 (ITA° phototype protection + low-key preservation) & Auto WB (Shades-of-Gray p=6)
//! - Strip-based 8-bit & true 16-bit `detail.rs` (denoise, texture, 4-mode sharpen, deterministic organic 35 mm grain)
//! - Full biophysical `skin_physics.rs` (De-Shine, Mixed Light LED, Blemish, Under-Eye, Eyes/Teeth, Heal Brush Q)
//! - 2-axis Plastyka 3D (`light_x`, `light_y`) + 3D background separation (`bg_exposure`)
//! - Dual-LUT (`lut_bg` + `lut_sk`) + true 16-bit `render_photo_u16` + genuine >256-level TIFF16/PNG16 export.
//!
//! Author: Jack4B.

use retusz_core::detail::{apply_detail_u16, apply_detail_u8};
use retusz_core::dnb::{apply_mask_strokes, dodge_burn_v2_u16, skin_mask};
use retusz_core::export::{export_photo, resize_linear_u16, ExportFormat, ExportOptions};
use retusz_core::params::{BrushStroke, HealStroke, MaskStroke, Params, Snapshot};
use retusz_core::pipeline::{build_studio_luts, render_photo_cpu, render_photo_u16};
use retusz_core::relight::relight_gain_2axis;
use retusz_core::settings::Settings;
use retusz_core::sidecar::Series;
use retusz_core::skin_physics::{
    apply_heal_strokes_u16, apply_heal_strokes_u8, apply_portrait_details_u16,
    apply_portrait_details_u8, deshine_gain, mixed_light_gain,
};
use retusz_core::tone::{
    apply_color_grading_oklab, apply_color_oklab, apply_oklab_chain, apply_skin_fill_oklch,
    apply_skin_oklch, apply_tone_lin, auto_tone_params, skin_ita_deg,
};
use retusz_core::wb::{apply_bradford01, auto_wb_scene};
use std::collections::HashSet;

fn synthetic_portrait_u8(w: usize, h: usize) -> (Vec<u8>, [[f32; 4]; 1], [[f32; 2]; 5]) {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            // Cool blue-green studio backdrop
            rgb[i] = 68;
            rgb[i + 1] = 104;
            rgb[i + 2] = 132;
        }
    }
    let fx = (w as f32) * 0.25;
    let fy = (h as f32) * 0.20;
    let fw = (w as f32) * 0.50;
    let fh = (h as f32) * 0.60;
    let cx = fx + 0.5 * fw;
    let cy = fy + 0.5 * fh;
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32 - cx) / (0.48 * fw);
            let dy = (y as f32 - cy) / (0.52 * fh);
            if dx * dx + dy * dy <= 1.0 {
                let i = (y * w + x) * 3;
                let pore = if ((x + y) & 1) == 0 { 2 } else { -2 };
                rgb[i] = (204 + pore).clamp(0, 255) as u8;
                rgb[i + 1] = (158 + pore).clamp(0, 255) as u8;
                rgb[i + 2] = (134 + pore).clamp(0, 255) as u8;
            }
        }
    }
    let lms = [
        [fx + 0.32 * fw, fy + 0.38 * fh],
        [fx + 0.68 * fw, fy + 0.38 * fh],
        [fx + 0.50 * fw, fy + 0.56 * fh],
        [fx + 0.36 * fw, fy + 0.76 * fh],
        [fx + 0.64 * fw, fy + 0.76 * fh],
    ];
    (rgb, [[fx, fy, fw, fh]], lms)
}

#[test]
fn test_params_v1_clean_original_and_python_sidecar_compat() {
    // Deserialize an exact Python v0.9.4 sidecar JSON payload
    let py_json = r#"{
        "strength": 0.75, "skin": 0.9, "exposure": 0.35, "contrast": 0.15,
        "brightness": 0.1, "dehaze": 0.2, "under_eye": 0.55, "grain": 0.35,
        "hsl_hue": [0.1, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0],
        "hsl_sat": [0.0, 0.1, 0.0, -0.3, 0.0, 0.2, 0.0, 0.0],
        "hsl_lum": [0.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0],
        "strokes": [{"mode": "dodge", "size": 0.04, "strength": 0.5, "softness": 0.6, "points": [[0.5, 0.5]]}],
        "heal_strokes": [{"size": 0.02, "points": [[0.45, 0.45]]}],
        "mask_strokes": [{"mode": "sub", "size": 0.03, "softness": 0.4, "points": [[0.3, 0.3]]}],
        "flag": 1, "rating": 4
    }"#;
    let p: Params = serde_json::from_str(py_json).expect("Python sidecar JSON must deserialize");
    assert!((p.under_eye - 0.55).abs() < 1e-5);
    assert!((p.grain - 0.35).abs() < 1e-5);
    assert_eq!(p.strokes.len(), 1);
    assert_eq!(p.heal_strokes.len(), 1);
    assert_eq!(p.mask_strokes.len(), 1);
    assert_eq!(p.flag, 1);
    assert_eq!(p.rating, 4);

    let clean = Params::clean_original(Some(&p));
    assert_eq!(clean.strength, 0.0);
    assert_eq!(clean.db, 0.0);
    assert_eq!(clean.plastic, 0.0);
    assert_eq!(clean.under_eye, 0.0);
    assert_eq!(clean.grain, 0.0);
    assert!(clean.strokes.is_empty());
    assert!(clean.heal_strokes.is_empty());
    assert!(clean.mask_strokes.is_empty());
    // Keeps rating & flag from `keep_from`
    assert_eq!(clean.rating, 4);
    assert_eq!(clean.flag, 1);

    let snap = Snapshot::new("Portret A", &p);
    assert_eq!(snap.name, "Portret A");
    assert_eq!(snap.params.under_eye, p.under_eye);
}

#[test]
fn test_series_sidecar_per_photo_isolation_and_settings() {
    let dir = std::env::temp_dir().join(format!("retusz_etap1_series_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p1 = dir.join("img1.jpg");
    let p2 = dir.join("img2.jpg");
    std::fs::write(&p1, b"x").unwrap();
    std::fs::write(&p2, b"y").unwrap();

    let mut ser = Series::load(&dir);
    let mut pr1 = Params::default();
    pr1.exposure = 0.4;
    pr1.flag = 1;
    pr1.rating = 5;
    pr1.heal_strokes.push(HealStroke { size: 0.02, points: vec![[0.5, 0.5]] });
    pr1.mask_strokes.push(MaskStroke { mode: "add".into(), size: 0.03, softness: 0.5, points: vec![[0.2, 0.2]] });
    pr1.strokes.push(BrushStroke { mode: "dodge".into(), size: 0.04, strength: 0.5, softness: 0.5, points: vec![[0.4, 0.4]] });
    ser.set_override(&p1, &pr1).unwrap();

    let mut pr2 = Params::default();
    pr2.flag = -1;
    pr2.rating = 2;
    ser.set_override(&p2, &pr2).unwrap();

    // Syncing global exposure/temp must NEVER overwrite per-photo flag, rating, or local strokes
    let mut synced = pr1.clone();
    synced.temp = 0.25;
    ser.sync_from_params(&[p1.clone(), p2.clone()], &synced).unwrap();

    let after2 = ser.params_for(&p2);
    assert!((after2.temp - 0.25).abs() < 1e-5);
    assert_eq!(after2.flag, -1, "flag leaked across photos!");
    assert_eq!(after2.rating, 2, "rating leaked across photos!");
    assert!(after2.heal_strokes.is_empty(), "heal_strokes leaked across photos!");
    assert!(after2.mask_strokes.is_empty(), "mask_strokes leaked across photos!");
    assert!(after2.strokes.is_empty(), "brush strokes leaked across photos!");

    // Settings recent_folders deduplication & roundtrip
    let cfg_path = dir.join("settings.json");
    let mut s = Settings::default();
    s.add_recent_folder(&dir);
    s.add_recent_folder(&dir);
    assert_eq!(s.recent_folders.len(), 1);
    s.window_mode = "fullscreen".into();
    s.save_to_path(&cfg_path).unwrap();
    let s2 = Settings::load_from_path(&cfg_path);
    assert_eq!(s2.window_mode, "fullscreen");
    assert_eq!(s2.recent_folders.len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_fused_oklab_chain_matches_staged_and_hsl8_spares_skin() {
    let mut p = Params::default();
    p.contrast = 0.25;
    p.brightness = 0.18;
    p.dehaze = 0.22;
    p.highlights = -0.30;
    p.shadows = 0.28;
    p.whites = 0.10;
    p.blacks = -0.08;
    p.skin_fill = 0.35;
    p.skin_cast = 0.40;
    p.skin_hue = 0.15;
    p.shadow_tone = -0.25;
    p.midtone_tone = 0.12;
    p.highlight_tone = 0.30;
    p.grading_balance = 0.10;
    p.hsl_green = -0.50;
    p.hsl_blue = 0.40;
    p.hsl_sat[3] = -0.45; // Green desat
    p.hsl_hue[5] = 0.25;  // Blue hue shift
    p.vibrance = 0.25;
    p.saturation = 0.10;

    let sample = [0.42f32, 0.28, 0.19];
    let fused_sk = apply_oklab_chain(sample, &p, true);
    let fused_bg = apply_oklab_chain(sample, &p, false);
    for c in 0..3 {
        assert!((0.0..=1.0).contains(&fused_sk[c]));
        assert!((0.0..=1.0).contains(&fused_bg[c]));
    }
    // Skin LUT gets skin_fill + skin_cast, so it must differ meaningfully from background LUT
    let diff: f32 = (0..3).map(|c| (fused_sk[c] - fused_bg[c]).abs()).sum();
    assert!(diff > 0.03, "dual LUT difference too small: {diff}");

    // Verify staged vs fused parity when skin_fill/cast/grading are applied on an interior colour
    let mut p_mid = Params::default();
    p_mid.contrast = 0.2;
    p_mid.brightness = 0.1;
    p_mid.saturation = 0.15;
    p_mid.vibrance = 0.2;
    p_mid.shadow_tone = -0.2;
    p_mid.highlight_tone = 0.2;
    let lin = [0.35f32, 0.26, 0.20];
    let f = apply_oklab_chain(lin, &p_mid, false);
    let s1 = apply_tone_lin(lin, p_mid.contrast, p_mid.highlights, p_mid.shadows, p_mid.whites, p_mid.blacks);
    let s2 = apply_color_grading_oklab(
        s1, p_mid.shadow_tone, p_mid.highlight_tone, p_mid.hsl_green, p_mid.hsl_blue,
        p_mid.midtone_tone, p_mid.grading_balance, &p_mid.hsl_hue, &p_mid.hsl_sat, &p_mid.hsl_lum, false,
    );
    let s3 = apply_color_oklab(s2, p_mid.saturation, p_mid.vibrance);
    // Brightness is extra in fused chain; with brightness=0 check tight parity
    let mut p_nob = p_mid.clone();
    p_nob.brightness = 0.0;
    let f_nob = apply_oklab_chain(lin, &p_nob, false);
    for c in 0..3 {
        assert!((f_nob[c] - s3[c]).abs() < 0.02, "fused vs staged diff ch {c}: {} vs {}", f_nob[c], s3[c]);
    }
    // Brightness > 0 must lift midtones
    assert!(f[0] + f[1] + f[2] > f_nob[0] + f_nob[1] + f_nob[2]);
    // Keep unused imports exercised
    let _ = apply_skin_fill_oklch(lin, 0.2);
    let _ = apply_skin_oklch(lin, 0.2, 0.1);
}

#[test]
fn test_auto_tone_ita_and_auto_wb_scene() {
    let (w, h) = (160, 160);
    // Dark phototype on low-key backdrop: must NOT be bleached above +0.7 EV
    let mut dark_rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let in_face = (40..120).contains(&x) && (35..125).contains(&y);
            if in_face {
                dark_rgb[i] = 108; dark_rgb[i + 1] = 74; dark_rgb[i + 2] = 56;
            } else {
                dark_rgb[i] = 18; dark_rgb[i + 1] = 20; dark_rgb[i + 2] = 24;
            }
        }
    }
    let faces_n = [[40.0 / w as f32, 35.0 / h as f32, 80.0 / w as f32, 90.0 / h as f32]];
    let ita = skin_ita_deg(&dark_rgb, w, h, &faces_n).expect("ITA° must be computed");
    assert!(ita < 10.0, "expected dark phototype ITA° < 10, got {ita}");
    let auto_dark = auto_tone_params(&dark_rgb, w, h, &faces_n);
    assert!(auto_dark.exposure <= 0.70, "dark low-key over-lifted: {}", auto_dark.exposure);

    // Warm ambient cast on neutral room background with face: Auto WB must cool down (temp < 0)
    let mut warm_scene = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let c = apply_bradford01([0.55, 0.55, 0.55], 0.45, -0.15);
            warm_scene[i] = (c[0] * 255.0) as u8;
            warm_scene[i + 1] = (c[1] * 255.0) as u8;
            warm_scene[i + 2] = (c[2] * 255.0) as u8;
        }
    }
    let (dt, dti) = auto_wb_scene(&warm_scene, w, h, &faces_n, 6.0, 0.78);
    assert!(dt < -0.15, "Auto WB should cool warm cast, got dt={dt}");
    assert!(dti > 0.02, "Auto WB should counter green cast, got dti={dti}");
}

#[test]
fn test_detail_strip_8bit_and_16bit_denoise_sharpen_and_grain() {
    let (w, h) = (96, 80);
    // Smooth 16-bit ramp + deterministic high-freq colour noise
    let mut img16 = vec![0u16; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let base = (12000 + x * 420) as i32;
            let n = if ((x * 7 + y * 13) & 1) == 0 { 1800 } else { -1800 };
            img16[i] = (base + n).clamp(0, 65535) as u16;
            img16[i + 1] = (base - n).clamp(0, 65535) as u16;
            img16[i + 2] = (base + n / 2).clamp(0, 65535) as u16;
        }
    }
    let denoised16 = apply_detail_u16(&img16, w, h, None, 0.0, "portrait", 0.0, 0.85, 0.0);
    // Chroma noise |R - G| must drop dramatically
    let diff_before: f64 = (0..(w * h)).map(|i| (img16[i * 3] as f64 - img16[i * 3 + 1] as f64).abs()).sum();
    let diff_after: f64 = (0..(w * h)).map(|i| (denoised16[i * 3] as f64 - denoised16[i * 3 + 1] as f64).abs()).sum();
    assert!(diff_after < diff_before * 0.45, "chroma denoise too weak: {diff_after} vs {diff_before}");

    // All 4 sharpen modes + organic grain must run cleanly and produce deterministic grain
    let flat8 = vec![128u8; w * h * 3];
    let g1 = apply_detail_u8(&flat8, w, h, None, 0.0, "portrait", 0.0, 0.0, 0.6);
    let g2 = apply_detail_u8(&flat8, w, h, None, 0.0, "portrait", 0.0, 0.0, 0.6);
    assert_eq!(g1, g2, "grain must be deterministic");
    let var_g: f64 = g1.chunks_exact(3).map(|p| (p[0] as f64 - 128.0).powi(2)).sum::<f64>() / (w * h) as f64;
    assert!(var_g > 8.0, "grain variance too low: {var_g}");

    for mode in ["portrait", "rl", "edges", "soft"] {
        let out = apply_detail_u8(&flat8, w, h, None, 0.6, mode, 0.25, 0.0, 0.0);
        assert_eq!(out.len(), flat8.len());
    }
}

#[test]
fn test_skin_physics_deshine_mixed_light_blemish_under_eye_eyes_teeth_and_heal() {
    let (w, h) = (160, 160);
    let (mut rgb, faces, lms) = synthetic_portrait_u8(w, h);
    let mask = skin_mask(&rgb, w, h, &faces);

    // 1. Add specular glare blob on forehead -> deshine_gain must pull it down
    let mut glare_rgb = rgb.clone();
    for y in 42..56 {
        for x in 72..88 {
            let i = (y * w + x) * 3;
            glare_rgb[i] = 248; glare_rgb[i + 1] = 236; glare_rgb[i + 2] = 228;
        }
    }
    let dg = deshine_gain(&glare_rgb, w, h, &mask, 0.9);
    let g_forehead = dg[(49 * w + 80) * 3];
    assert!(g_forehead < -0.05, "deshine should reduce forehead glare, got {g_forehead}");

    // 2. Split-lit face (left chalk-white, right magenta LED) -> mixed_light_gain unifies both halves
    let mut split_rgb = rgb.clone();
    for y in 36..124 {
        for x in 42..118 {
            let i = (y * w + x) * 3;
            if x < 80 {
                split_rgb[i] = 228; split_rgb[i + 1] = 222; split_rgb[i + 2] = 220;
            } else {
                split_rgb[i] = 220; split_rgb[i + 1] = 96; split_rgb[i + 2] = 148;
            }
        }
    }
    let mlg = mixed_light_gain(&split_rgb, w, h, &mask, &faces, Some(&[lms]), 0.85);
    // Right magenta side should gain green relative to red
    let idx_r = (80 * w + 96) * 3;
    assert!(mlg[idx_r + 1] > mlg[idx_r], "mixed_light should boost green on magenta side: {:?}", &mlg[idx_r..idx_r + 3]);

    // 3. Red acne blemish + dark under-eye crescent + yellow teeth -> apply_portrait_details fixes all three
    // Red blemish on cheek
    for y in 86..92 {
        for x in 96..102 {
            let i = (y * w + x) * 3;
            rgb[i] = 200; rgb[i + 1] = 95; rgb[i + 2] = 88;
        }
    }
    // Dark purple under-eye circle below right eye
    let re = lms[0];
    let d_eye = lms[1][0] - lms[0][0];
    let uy_c = (re[1] + 0.27 * d_eye) as usize;
    let ux_c = re[0] as usize;
    for y in (uy_c.saturating_sub(3))..=(uy_c + 3).min(h - 1) {
        for x in (ux_c.saturating_sub(6))..=(ux_c + 6).min(w - 1) {
            let i = (y * w + x) * 3;
            rgb[i] = 152; rgb[i + 1] = 114; rgb[i + 2] = 118;
        }
    }
    // Yellowish teeth between mouth corners
    let mx = (0.5 * (lms[3][0] + lms[4][0])) as usize;
    let my = (0.5 * (lms[3][1] + lms[4][1])) as usize;
    for y in (my.saturating_sub(3))..=(my + 3).min(h - 1) {
        for x in (mx.saturating_sub(6))..=(mx + 6).min(w - 1) {
            let i = (y * w + x) * 3;
            rgb[i] = 215; rgb[i + 1] = 205; rgb[i + 2] = 148;
        }
    }

    let fixed = apply_portrait_details_u8(&rgb, w, h, &mask, &faces, Some(&[lms]), 0.85, 0.85, 0.85);
    // Blemish green channel must rise toward clean cheek skin
    let bi = (89 * w + 99) * 3;
    assert!(fixed[bi + 1] > rgb[bi + 1] + 10, "blemish not healed: {} -> {}", rgb[bi + 1], fixed[bi + 1]);
    // Under-eye must lift
    let ui = (uy_c * w + ux_c) * 3;
    assert!(fixed[ui] > rgb[ui] + 4, "under-eye not lifted: {} -> {}", rgb[ui], fixed[ui]);
    // Teeth blue channel must rise (less yellow)
    let ti = (my * w + mx) * 3;
    assert!(fixed[ti + 2] > rgb[ti + 2] + 8, "teeth not whitened: {} -> {}", rgb[ti + 2], fixed[ti + 2]);

    // 16-bit portrait details & heal strokes must work natively on u16
    let rgb16: Vec<u16> = rgb.iter().map(|&v| (v as u16) * 257).collect();
    let fixed16 = apply_portrait_details_u16(&rgb16, w, h, &mask, &faces, Some(&[lms]), 0.85, 0.85, 0.85);
    assert!(fixed16[bi + 1] > rgb16[bi + 1] + 2000);

    let heal = vec![HealStroke { size: 0.035, points: vec![[99.0 / w as f32, 89.0 / h as f32]] }];
    let h8 = apply_heal_strokes_u8(&rgb, w, h, &heal);
    let h16 = apply_heal_strokes_u16(&rgb16, w, h, &heal);
    assert!(h8[bi + 1] > rgb[bi + 1] + 15, "heal brush 8-bit failed: {} -> {}", rgb[bi + 1], h8[bi + 1]);
    assert!(h16[bi + 1] > rgb16[bi + 1] + 3500, "heal brush 16-bit failed");
}

#[test]
fn test_mask_strokes_2axis_relight_and_true_16bit_pipeline_export() {
    let (w, h) = (128, 128);
    let (rgb8, faces, _lms) = synthetic_portrait_u8(w, h);
    let mut m = skin_mask(&rgb8, w, h, &faces);
    let sub_stroke = vec![MaskStroke {
        mode: "sub".into(),
        size: 0.08,
        softness: 0.3,
        points: vec![[0.5, 0.5]],
    }];
    m = apply_mask_strokes(&m, w, h, &sub_stroke, Some(&rgb8));
    assert!(m[(h / 2) * w + (w / 2)] < 0.25, "sub mask stroke did not erase centre");

    // 2-axis Plastyka 3D + bg_exposure separation
    let n = w * h;
    let mut depth = vec![0.1f32; n];
    let mut fg = vec![0.0f32; n];
    let l_star = vec![60.0f32; n];
    for y in 30..98 {
        for x in 30..98 {
            let r2 = ((x as f32 - 64.0) / 34.0).powi(2) + ((y as f32 - 64.0) / 34.0).powi(2);
            if r2 < 1.0 {
                depth[y * w + x] = 0.85 - 0.3 * r2;
                fg[y * w + x] = 1.0;
            }
        }
    }
    let g_bg = relight_gain_2axis(&depth, &fg, &l_star, None, w, h, 0.6, 0.65, -0.35, -0.5);
    assert!(g_bg[5 * w + 5] < -0.10, "bg_exposure=-0.5 must darken background, got {}", g_bg[5 * w + 5]);

    // True 16-bit gradient: render_photo_u16 + TIFF16 & PNG16 export must preserve >256 unique levels!
    let (gw, gh) = (512, 32);
    let mut grad16 = vec![0u16; gw * gh * 3];
    for y in 0..gh {
        for x in 0..gw {
            let i = (y * gw + x) * 3;
            let v = ((x as f32 / (gw - 1) as f32) * 52000.0 + 4000.0) as u16;
            grad16[i] = v;
            grad16[i + 1] = v;
            grad16[i + 2] = v;
        }
    }
    let mut p = Params::clean_original(None);
    p.exposure = 0.20;
    p.contrast = 0.12;
    p.db = 0.25;
    let (out16, ow, oh) = render_photo_u16(&grad16, gw, gh, &p, &[], None, None, None);
    assert_eq!((ow, oh), (gw, gh));
    let uniq: HashSet<u16> = (0..gw).map(|x| out16[x * 3]).collect();
    assert!(uniq.len() > 380, "true 16-bit pipeline quantized gradient! unique={}", uniq.len());

    // 16-bit D&B direct test
    let db16 = dodge_burn_v2_u16(&grad16, gw, gh, &vec![0.0f32; gw * gh], &[], 0.5);
    assert_eq!(db16.len(), grad16.len());

    // Dual-LUT builder check
    let (lut_bg, lut_sk) = build_studio_luts(&p, None, None);
    assert_eq!(lut_bg.n, 33);
    assert_eq!(lut_sk.n, 33);

    // Linear-light 16-bit resize
    let (res16, rw, rh) = resize_linear_u16(&out16, gw, gh, 256, 16);
    assert_eq!((rw, rh), (256, 16));
    assert_eq!(res16.len(), 256 * 16 * 3);

    // Genuine 16-bit TIFF & PNG export roundtrip
    let dir = std::env::temp_dir().join(format!("retusz_etap1_export_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for (fmt, ext) in [(ExportFormat::Tiff16, "tif"), (ExportFormat::Png16, "png")] {
        let out_path = dir.join(format!("grad.{ext}"));
        let opts = ExportOptions { format: fmt, ..ExportOptions::default() };
        export_photo(&out16, gw, gh, &out_path, &opts).unwrap();
        let loaded = image::open(&out_path).unwrap().to_rgb16();
        let file_uniq: HashSet<u16> = (0..gw as u32).map(|x| loaded.get_pixel(x, 0)[0]).collect();
        assert!(file_uniq.len() > 380, "{ext} 16-bit export quantized! unique={}", file_uniq.len());
    }

    // 8-bit full render sanity
    let (out8, r8w, r8h) = render_photo_cpu(&rgb8, w, h, &p, &faces, Some(&depth), None);
    assert_eq!((r8w, r8h), (w, h));
    assert_eq!(out8.len(), rgb8.len());

    let _ = std::fs::remove_dir_all(&dir);
}
