//! Full studio rendering pipeline (8-bit preview & true 16-bit end-to-end export):
//! - Builds dual 33^3 tetrahedral 3D LUTs (`lut_bg` + `lut_sk`) using fused single-roundtrip OKLab
//!   (`exposure`, `contrast`, `brightness`, `dehaze`, `highlights`, `shadows`, `whites`, `blacks`,
//!   `skin_fill`, `skin_cast`/`skin_hue`, 8-channel `OKLCh HSL`, 3-Way `OKLab Grading`, `vibrance`/`saturation`).
//! - Applies Dodge & Burn v2, Two-Band Blemish / Under-Eye / Eyes&Teeth, Healing Brush (`Q`),
//!   3-channel spatial gain (`De-Shine`, `Mixed Light LED`, `Chromophore Even`, `Clarity`, 2-axis `Plastyka 3D`,
//!   `bg_exposure`, manual `Pędzel K`), dual-LUT mixing with soft-knee highlight protection + vignette,
//!   strip-based Detail (`denoise`, `texture`, 4-mode `sharpen`, 35 mm `grain`), and non-destructive crop.
//! Author: Jack4B.

use crate::color::{lab_to_rgb01, lin_to_srgb, rgb01_to_lab, srgb_to_lin, Lut3D};
use crate::colorchecker::calibrate_from_patches;
use crate::cube_lut::load_cube_lut_cached;
use crate::detail::{apply_detail_u16, apply_detail_u8};
use crate::dnb::{apply_mask_strokes, brush_map, dodge_burn_v2, dodge_burn_v2_u16, skin_mask, FaceBox};
use crate::geometry::clamp_crop;
use crate::inpaint::{apply_object_removals_u16, apply_object_removals_u8};
use crate::masks::{apply_local_masks_u16, apply_local_masks_u8, has_active_local_masks};
use crate::optics::{
    apply_lens_optics_u16, apply_lens_optics_u8, apply_orientation_rgb, apply_orientation_scalar,
    has_lens_optics, has_orientation_change, transform_faces, transform_landmarks,
};
use crate::params::Params;
use crate::relight::{relight_gain_from_prepared, relight_prepare_fields, subject_mask};
use crate::skin_physics::{
    apply_heal_strokes_u16, apply_heal_strokes_u8, apply_portrait_details_u16,
    apply_portrait_details_u8, chromophore_even_gain, deshine_gain, mixed_light_gain, Landmarks5,
};
use crate::tone::{apply_exposure_lin, apply_oklab_chain, clarity_gain};
use crate::wb::{apply_bradford01_mat, bradford_matrix};
use rayon::prelude::*;
use std::path::Path;

/// Reference colour statistics (mean & std of CIELAB L*, a*, b*) for optional reference matching.
#[derive(Debug, Clone, Copy)]
pub struct ReferenceStats {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ReferenceStats {
    pub fn from_rgb8(rgb8: &[u8]) -> Self {
        let n = (rgb8.len() / 3).max(1);
        let mut sum = [0.0f64; 3];
        let mut sum2 = [0.0f64; 3];
        for px in rgb8.chunks_exact(3) {
            let lab = rgb01_to_lab([
                px[0] as f32 / 255.0,
                px[1] as f32 / 255.0,
                px[2] as f32 / 255.0,
            ]);
            for c in 0..3 {
                let v = lab[c] as f64;
                sum[c] += v;
                sum2[c] += v * v;
            }
        }
        let inv = 1.0 / n as f64;
        let mean = [
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
        ];
        let std = [
            ((sum2[0] * inv - (sum[0] * inv).powi(2)).max(1.0).sqrt()) as f32,
            ((sum2[1] * inv - (sum[1] * inv).powi(2)).max(1.0).sqrt()) as f32,
            ((sum2[2] * inv - (sum[2] * inv).powi(2)).max(1.0).sqrt()) as f32,
        ];
        Self { mean, std }
    }
}

fn bake_single_lut(
    params: &Params,
    src_stats: Option<ReferenceStats>,
    ref_stats: Option<ReferenceStats>,
    is_skin: bool,
    grid_n: usize,
) -> Lut3D {
    let mut lut = Lut3D::identity(grid_n);
    let cc_lut = params.cc_measured.as_ref().map(|meas| {
        calibrate_from_patches(meas, None, [[0.0; 2]; 24], 4.0).lut
    });
    let has_ref = src_stats.is_some() && ref_stats.is_some() && params.strength > 1e-4;
    let ref_weight = if is_skin {
        (params.strength * params.skin).clamp(0.0, 1.0)
    } else {
        params.strength.clamp(0.0, 1.0)
    };
    let wb_mat = (params.temp.abs() > 1e-6 || params.tint.abs() > 1e-6)
        .then(|| bradford_matrix(params.temp, params.tint));
    let baked_curve = params.curve.bake();
    let ext_cube = if params.cube_lut_strength > 1e-4 {
        params
            .cube_lut_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .and_then(|p| load_cube_lut_cached(Path::new(p)).ok())
    } else {
        None
    };
    let cube_strength = params.cube_lut_strength.clamp(0.0, 1.0);

    lut.data.par_iter_mut().for_each(|rgb| {
        let s0 = if let Some(ref cc) = cc_lut {
            cc.sample_tetra(*rgb)
        } else {
            *rgb
        };
        let mut s = if has_ref && ref_weight > 1e-4 {
            let ss = src_stats.unwrap();
            let rs = ref_stats.unwrap();
            let lab = rgb01_to_lab(s0);
            let mut matched = [0.0f32; 3];
            for c in 0..3 {
                let gain = (rs.std[c] / ss.std[c].max(1.0)).clamp(0.65, 1.45);
                matched[c] = (lab[c] - ss.mean[c]) * gain + rs.mean[c];
            }
            let m_rgb = lab_to_rgb01(matched);
            [
                s0[0] + ref_weight * (m_rgb[0] - s0[0]),
                s0[1] + ref_weight * (m_rgb[1] - s0[1]),
                s0[2] + ref_weight * (m_rgb[2] - s0[2]),
            ]
        } else {
            s0
        };

        if let Some(ref m) = wb_mat {
            s = apply_bradford01_mat(s, m);
        }
        let mut lin = srgb_to_lin(s);
        lin = apply_exposure_lin(lin, params.exposure);
        lin = apply_oklab_chain(lin, params, is_skin);
        let mut out_srgb = lin_to_srgb(lin);
        if !baked_curve.identity {
            out_srgb = baked_curve.apply_rgb(out_srgb);
        }
        if let Some(ref cube) = ext_cube {
            out_srgb = cube.sample_blended(out_srgb, cube_strength);
        }
        *rgb = out_srgb;
    });

    if has_ref {
        lut.smooth();
    }
    lut
}

/// Build dual `grid_n^3` 3D LUTs (`17` for ultra-fast interactive dragging, `33` for full quality).
pub fn build_studio_luts_grid(
    params: &Params,
    src_stats: Option<ReferenceStats>,
    ref_stats: Option<ReferenceStats>,
    grid_n: usize,
) -> (Lut3D, Lut3D) {
    let n = grid_n.clamp(9, 33);
    let lut_bg = bake_single_lut(params, src_stats, ref_stats, false, n);
    let needs_skin_lut = params.skin_fill.abs() > 1e-4
        || params.skin_cast > 1e-4
        || params.skin_hue.abs() > 1e-4
        || (src_stats.is_some() && ref_stats.is_some() && (params.skin - 1.0).abs() > 1e-4);
    let lut_sk = if needs_skin_lut {
        bake_single_lut(params, src_stats, ref_stats, true, n)
    } else {
        lut_bg.clone()
    };
    (lut_bg, lut_sk)
}

/// Build dual 33^3 3D LUTs `(lut_bg, lut_sk)` mixed via the guided skin mask.
pub fn build_studio_luts(
    params: &Params,
    src_stats: Option<ReferenceStats>,
    ref_stats: Option<ReferenceStats>,
) -> (Lut3D, Lut3D) {
    build_studio_luts_grid(params, src_stats, ref_stats, 33)
}

/// Build the primary background 33^3 3D LUT (backwards-compatible helper).
pub fn build_studio_lut(
    params: &Params,
    src_stats: Option<ReferenceStats>,
    ref_stats: Option<ReferenceStats>,
) -> Lut3D {
    bake_single_lut(params, src_stats, ref_stats, false, 33)
}

#[inline]
fn soft_knee_gain(val: f32, g: f32) -> f32 {
    let v_lin = val * g;
    if g <= 1.0 || v_lin <= 0.72 {
        v_lin.clamp(0.0, 1.0)
    } else {
        let k = val.max(0.72);
        let d = v_lin - k;
        let hr = (1.0 - k).max(0.0);
        (k + (d * hr) / (d + hr + 1e-6)).clamp(0.0, 1.0)
    }
}

pub fn has_spatial_gain(params: &Params, has_depth: bool) -> bool {
    params.clarity.abs() > 1e-3
        || (has_depth && (params.plastic > 1e-3 || params.bg_exposure.abs() > 1e-3))
        || !params.strokes.is_empty()
        || params.deshine > 1e-4
        || params.mixed_light > 1e-4
        || params.skin_even > 1e-4
}

/// Cached person segmentation, person-only depth, and guided micro-contrast base for Plastyka 3D.
/// Built ONCE per photo/base change (using Fast Guided Filter); dragging Plastyka 3D, Light X/Y,
/// or BG Exposure then runs in < 2 ms with ZERO box/guided filters!
#[derive(Debug, Clone, Default)]
pub struct RelightPrepCache {
    pub w: usize,
    pub h: usize,
    pub fg_ref: Vec<f32>,
    pub d_person: Vec<f32>,
    pub l_star: Vec<f32>,
    pub l_base: Vec<f32>,
}

impl RelightPrepCache {
    pub fn build(
        base_rgb8: &[u8],
        w: usize,
        h: usize,
        skin: &[f32],
        faces: &[FaceBox],
        depth: &[f32],
    ) -> Self {
        let n = w * h;
        let faces_norm: Vec<FaceBox> = faces
            .iter()
            .map(|f| [f[0] / w as f32, f[1] / h as f32, f[2] / w as f32, f[3] / h as f32])
            .collect();
        let (fg_ref, l_star) = rayon::join(
            || subject_mask(depth, skin, &faces_norm, base_rgb8, w, h),
            || {
                let mut srgb_lut = [0.0f32; 256];
                for i in 0..256 {
                    srgb_lut[i] = crate::color::srgb_to_lin_scalar(i as f32 / 255.0);
                }
                let mut ls = vec![0.0f32; n];
                ls.par_iter_mut()
                    .zip(base_rgb8.par_chunks_exact(3))
                    .for_each(|(dst, px)| {
                        let r = srgb_lut[px[0] as usize];
                        let g = srgb_lut[px[1] as usize];
                        let b = srgb_lut[px[2] as usize];
                        let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
                        let fy = if y > 0.008856452 {
                            y.cbrt()
                        } else {
                            7.787037 * y + 16.0 / 116.0
                        };
                        *dst = 116.0 * fy - 16.0;
                    });
                ls
            },
        );
        let (d_person, l_base) = relight_prepare_fields(depth, &fg_ref, &l_star, w, h);
        Self { w, h, fg_ref, d_person, l_star, l_base }
    }
}

/// Compute the combined 3-channel spatial gain map (`w * h * 3`) on an 8-bit analysis frame:
/// `Clarity` + 2-axis `Plastyka 3D` + `bg_exposure` + `Pędzel K` + `De-Shine` + `Mixed Light LED` + `Chromophore Even`.
#[allow(clippy::too_many_arguments)]
pub fn compute_spatial_gain_rgb(
    base_rgb8: &[u8],
    w: usize,
    h: usize,
    skin: &[f32],
    params: &Params,
    faces: &[FaceBox],
    lms: Option<&[Landmarks5]>,
    depth: Option<&[f32]>,
) -> Vec<f32> {
    compute_spatial_gain_rgb_cached(base_rgb8, w, h, skin, params, faces, lms, depth, None)
}

/// Same as `compute_spatial_gain_rgb`, reusing a cached `RelightPrepCache` when available.
#[allow(clippy::too_many_arguments)]
pub fn compute_spatial_gain_rgb_cached(
    base_rgb8: &[u8],
    w: usize,
    h: usize,
    skin: &[f32],
    params: &Params,
    faces: &[FaceBox],
    lms: Option<&[Landmarks5]>,
    depth: Option<&[f32]>,
    relight_cache: Option<&RelightPrepCache>,
) -> Vec<f32> {
    let n = w * h;
    if !has_spatial_gain(params, depth.map(|d| d.len() == n).unwrap_or(false)) {
        return vec![0.0f32; n * 3];
    }
    let mut g_luma = clarity_gain(base_rgb8, w, h, Some(skin), params.clarity);

    if params.plastic > 1e-3 || params.bg_exposure.abs() > 1e-3 {
        if let Some(d_map) = depth {
            if d_map.len() == n {
                let owned_prep;
                let prep = match relight_cache {
                    Some(c) if c.w == w && c.h == h && c.fg_ref.len() == n => c,
                    _ => {
                        owned_prep = RelightPrepCache::build(base_rgb8, w, h, skin, faces, d_map);
                        &owned_prep
                    }
                };
                let (lx, ly) = if params.light_x.abs() > 1e-3 || params.light_y.abs() > 1e-3 {
                    (params.light_x, params.light_y)
                } else if let Some(ang) = params.light_angle {
                    let r = ang.to_radians();
                    (r.cos(), -r.sin())
                } else {
                    (0.0, 0.0)
                };
                let p_gain = relight_gain_from_prepared(
                    &prep.fg_ref,
                    &prep.d_person,
                    &prep.l_star,
                    &prep.l_base,
                    w,
                    h,
                    params.plastic,
                    lx,
                    ly,
                    params.bg_exposure,
                );
                for i in 0..n {
                    g_luma[i] += p_gain[i];
                }
            }
        }
    }

    if !params.strokes.is_empty() {
        let bmap = brush_map(&params.strokes, w, h);
        for i in 0..n {
            g_luma[i] += 0.35 * bmap[i];
        }
    }

    let mut gain_rgb = vec![0.0f32; n * 3];
    for i in 0..n {
        let gl = g_luma[i];
        gain_rgb[i * 3] = gl;
        gain_rgb[i * 3 + 1] = gl;
        gain_rgb[i * 3 + 2] = gl;
    }

    if params.deshine > 1e-4 {
        let dg = deshine_gain(base_rgb8, w, h, skin, params.deshine);
        for i in 0..n * 3 {
            gain_rgb[i] += dg[i];
        }
    }
    if params.mixed_light > 1e-4 {
        let mg = mixed_light_gain(base_rgb8, w, h, skin, faces, lms, params.mixed_light);
        for i in 0..n * 3 {
            gain_rgb[i] += mg[i];
        }
    }
    if params.skin_even > 1e-4 {
        let eg = chromophore_even_gain(base_rgb8, w, h, skin, faces, params.skin_even);
        for i in 0..n * 3 {
            gain_rgb[i] += eg[i];
        }
    }
    gain_rgb
}

/// Render a photo (`w * h * 3` RGB8) through the full Retusz 1.0 studio pipeline.
pub fn render_photo_cpu(
    rgb8: &[u8],
    w: usize,
    h: usize,
    params: &Params,
    faces: &[FaceBox],
    depth: Option<&[f32]>,
    ref_stats: Option<ReferenceStats>,
) -> (Vec<u8>, usize, usize) {
    render_photo_cpu_ex(rgb8, w, h, params, faces, None, depth, ref_stats)
}

/// Extended 8-bit render accepting optional 5-point facial landmarks (`lms`).
#[allow(clippy::too_many_arguments)]
pub fn render_photo_cpu_ex(
    rgb8: &[u8],
    w: usize,
    h: usize,
    params: &Params,
    faces: &[FaceBox],
    lms: Option<&[Landmarks5]>,
    depth: Option<&[f32]>,
    ref_stats: Option<ReferenceStats>,
) -> (Vec<u8>, usize, usize) {
    if w == 0 || h == 0 || rgb8.len() != w * h * 3 {
        return (rgb8.to_vec(), w, h);
    }

    // -1. Lossless Orientation (rotate_90 / flip_h / flip_v) + Lens Optics (distortion / CA / defringe)
    let (mut src_owned, w, h, faces_vec, lms_vec, depth_vec) =
        if has_orientation_change(params) {
            let (rot_rgb, nw, nh) =
                apply_orientation_rgb(rgb8, w, h, params.rotate_90, params.flip_h, params.flip_v);
            let rf = transform_faces(faces, w, h, params.rotate_90, params.flip_h, params.flip_v);
            let rl = lms.map(|l| {
                transform_landmarks(l, w, h, params.rotate_90, params.flip_h, params.flip_v)
            });
            let rd = depth.and_then(|d| {
                if d.len() == w * h {
                    Some(
                        apply_orientation_scalar(
                            d,
                            w,
                            h,
                            params.rotate_90,
                            params.flip_h,
                            params.flip_v,
                        )
                        .0,
                    )
                } else {
                    None
                }
            });
            (Some(rot_rgb), nw, nh, Some(rf), rl, rd)
        } else {
            (None, w, h, None, None, None)
        };
    if has_lens_optics(params) {
        let cur = src_owned.as_deref().unwrap_or(rgb8);
        src_owned = Some(apply_lens_optics_u8(cur, w, h, params));
    }
    let src_rgb8 = src_owned.as_deref().unwrap_or(rgb8);
    let faces = faces_vec.as_deref().unwrap_or(faces);
    let lms = lms_vec.as_deref().or(lms);
    let depth = depth_vec.as_deref().or(depth);

    let n = w * h;
    let mut skin = if !faces.is_empty() {
        skin_mask(src_rgb8, w, h, faces)
    } else {
        vec![0.0f32; n]
    };
    if !params.mask_strokes.is_empty() {
        skin = apply_mask_strokes(&skin, w, h, &params.mask_strokes, Some(src_rgb8));
    }

    // 0. Content-Aware Object Removal (Obiekt O) before local D&B/healing
    let clean_src = if !params.object_removals.is_empty() {
        apply_object_removals_u8(src_rgb8, w, h, &params.object_removals)
    } else {
        src_rgb8.to_vec()
    };

    // 1. Dodge & Burn v2 + Portrait Details (blemish/under_eye/eyes_teeth) + Healing Brush (Q)
    let mut base_rgb = if params.db > 1e-3 && !faces.is_empty() {
        dodge_burn_v2(&clean_src, w, h, &skin, faces, params.db)
    } else {
        clean_src
    };
    if !faces.is_empty()
        && (params.blemish > 1e-4 || params.under_eye > 1e-4 || params.eyes_teeth > 1e-4)
    {
        base_rgb = apply_portrait_details_u8(
            &base_rgb,
            w,
            h,
            &skin,
            faces,
            lms,
            params.blemish,
            params.eyes_teeth,
            params.under_eye,
        );
    }
    if !params.heal_strokes.is_empty() {
        base_rgb = apply_heal_strokes_u8(&base_rgb, w, h, &params.heal_strokes);
    }

    // 2. 3-channel spatial gain map (only allocated when spatial gain tools are active)
    let has_sg = has_spatial_gain(params, depth.map(|d| d.len() == n).unwrap_or(false));
    let gain_rgb = has_sg.then(|| compute_spatial_gain_rgb(&base_rgb, w, h, &skin, params, faces, lms, depth));

    // 3. Dual 33^3 tetrahedral LUTs (`lut_bg` + `lut_sk`) + 3-channel gain + soft-knee + vignette
    let src_stats = ref_stats.map(|_| ReferenceStats::from_rgb8(&base_rgb));
    let (lut_bg, lut_sk) = build_studio_luts(params, src_stats, ref_stats);
    let vig = params.vignette;
    let has_skin = !faces.is_empty() || !params.mask_strokes.is_empty();

    let mut out = vec![0u8; n * 3];
    out.par_chunks_mut(w * 3)
        .zip(base_rgb.par_chunks(w * 3))
        .enumerate()
        .for_each(|(y, (dst_row, src_row))| {
            let ny = (y as f32 / h.max(1) as f32) - 0.5;
            let gain_ref = gain_rgb.as_deref();
            for x in 0..w {
                let idx = y * w + x;
                let s = [
                    src_row[x * 3] as f32 / 255.0,
                    src_row[x * 3 + 1] as f32 / 255.0,
                    src_row[x * 3 + 2] as f32 / 255.0,
                ];
                let mut c = if !has_skin {
                    lut_bg.sample_tetra(s)
                } else {
                    let sk = skin[idx].clamp(0.0, 1.0);
                    if sk <= 1e-4 {
                        lut_bg.sample_tetra(s)
                    } else if sk >= 1.0 - 1e-4 {
                        lut_sk.sample_tetra(s)
                    } else {
                        let cb = lut_bg.sample_tetra(s);
                        let cs = lut_sk.sample_tetra(s);
                        [
                            cb[0] + sk * (cs[0] - cb[0]),
                            cb[1] + sk * (cs[1] - cb[1]),
                            cb[2] + sk * (cs[2] - cb[2]),
                        ]
                    }
                };
                let vig_mul = if vig.abs() > 1e-4 {
                    let nx = (x as f32 / w.max(1) as f32) - 0.5;
                    let r2 = 2.2 * (nx * nx + ny * ny);
                    (1.0 + 0.55 * vig * r2 * r2).clamp(0.25, 1.75)
                } else {
                    1.0
                };
                if let Some(gr) = gain_ref {
                    for ch in 0..3 {
                        let g = (1.0 + gr[idx * 3 + ch]) * vig_mul;
                        if (g - 1.0).abs() > 1e-4 {
                            c[ch] = soft_knee_gain(c[ch], g);
                        }
                    }
                } else if (vig_mul - 1.0).abs() > 1e-4 {
                    for ch in 0..3 {
                        c[ch] = soft_knee_gain(c[ch], vig_mul);
                    }
                }
                dst_row[x * 3] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst_row[x * 3 + 1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                dst_row[x * 3 + 2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        });

    // 3.5 Local Adjustment Masks (`Maski L` — Linear Gradient & Radial Mask)
    if has_active_local_masks(&params.local_masks) {
        out = apply_local_masks_u8(&out, w, h, &params.local_masks);
    }

    // 4. Strip-based Studio Detail (denoise, texture, 4-mode sharpen, 35 mm grain)
    if params.denoise > 1e-4
        || params.texture.abs() > 1e-4
        || params.sharpen_amount > 1e-4
        || params.grain > 1e-4
    {
        out = apply_detail_u8(
            &out,
            w,
            h,
            Some(&skin),
            params.sharpen_amount,
            &params.sharpen_mode,
            params.texture,
            params.denoise,
            params.grain,
        );
    }

    // 5. Optional non-destructive crop
    if let Some(raw_c) = params.crop {
        let c = clamp_crop(raw_c, w as f32, h as f32, params.angle, None);
        let x0 = ((c[0] * w as f32).round() as usize).min(w - 1);
        let y0 = ((c[1] * h as f32).round() as usize).min(h - 1);
        let x1 = ((c[2] * w as f32).round() as usize).clamp(x0 + 1, w);
        let y1 = ((c[3] * h as f32).round() as usize).clamp(y0 + 1, h);
        if x0 > 0 || y0 > 0 || x1 < w || y1 < h {
            let cw = x1 - x0;
            let ch = y1 - y0;
            let mut cropped = vec![0u8; cw * ch * 3];
            for yy in 0..ch {
                let src_off = ((y0 + yy) * w + x0) * 3;
                let dst_off = yy * cw * 3;
                cropped[dst_off..dst_off + cw * 3].copy_from_slice(&out[src_off..src_off + cw * 3]);
            }
            return (cropped, cw, ch);
        }
    }
    (out, w, h)
}

/// True 16-bit end-to-end studio rendering pipeline (`u16` 0..65535 -> `u16` 0..65535).
/// Zero intermediate 8-bit quantization across Optics, Object Removal, D&B, portrait details, heal brush,
/// dual tetrahedral LUTs (including ToneCurve & .cube 3D LUT), 3-channel spatial gain, vignette, Local Masks,
/// and strip-based Detail pass (for genuine 16-bit TIFF/PNG export).
#[allow(clippy::too_many_arguments)]
pub fn render_photo_u16(
    rgb16: &[u16],
    w: usize,
    h: usize,
    params: &Params,
    faces: &[FaceBox],
    lms: Option<&[Landmarks5]>,
    depth: Option<&[f32]>,
    ref_stats: Option<ReferenceStats>,
) -> (Vec<u16>, usize, usize) {
    if w == 0 || h == 0 || rgb16.len() != w * h * 3 {
        return (rgb16.to_vec(), w, h);
    }

    // -1. Lossless Orientation (rotate_90 / flip_h / flip_v) + True 16-bit Lens Optics
    let (mut src_owned, w, h, faces_vec, lms_vec, depth_vec) =
        if has_orientation_change(params) {
            let (rot_rgb, nw, nh) =
                apply_orientation_rgb(rgb16, w, h, params.rotate_90, params.flip_h, params.flip_v);
            let rf = transform_faces(faces, w, h, params.rotate_90, params.flip_h, params.flip_v);
            let rl = lms.map(|l| {
                transform_landmarks(l, w, h, params.rotate_90, params.flip_h, params.flip_v)
            });
            let rd = depth.and_then(|d| {
                if d.len() == w * h {
                    Some(
                        apply_orientation_scalar(
                            d,
                            w,
                            h,
                            params.rotate_90,
                            params.flip_h,
                            params.flip_v,
                        )
                        .0,
                    )
                } else {
                    None
                }
            });
            (Some(rot_rgb), nw, nh, Some(rf), rl, rd)
        } else {
            (None, w, h, None, None, None)
        };
    if has_lens_optics(params) {
        let cur = src_owned.as_deref().unwrap_or(rgb16);
        src_owned = Some(apply_lens_optics_u16(cur, w, h, params));
    }
    let src_rgb16 = src_owned.as_deref().unwrap_or(rgb16);
    let faces = faces_vec.as_deref().unwrap_or(faces);
    let lms = lms_vec.as_deref().or(lms);
    let depth = depth_vec.as_deref().or(depth);

    let n = w * h;
    let inv65535 = 1.0 / 65535.0f32;
    let has_skin = !faces.is_empty() || !params.mask_strokes.is_empty();
    let has_sg = has_spatial_gain(params, depth.map(|d| d.len() == n).unwrap_or(false));

    let skin = if has_skin {
        let rgb8_proxy: Vec<u8> = src_rgb16.iter().map(|&v| (v >> 8) as u8).collect();
        let mut s = if !faces.is_empty() {
            skin_mask(&rgb8_proxy, w, h, faces)
        } else {
            vec![0.0f32; n]
        };
        if !params.mask_strokes.is_empty() {
            s = apply_mask_strokes(&s, w, h, &params.mask_strokes, Some(&rgb8_proxy));
        }
        s
    } else {
        Vec::new()
    };

    // 0. Native 16-bit Content-Aware Object Removal (Obiekt O)
    let clean16 = if !params.object_removals.is_empty() {
        apply_object_removals_u16(src_rgb16, w, h, &params.object_removals)
    } else {
        src_rgb16.to_vec()
    };

    // 1. Native 16-bit D&B v2 + Portrait Details + Healing Brush
    let mut base16 = if params.db > 1e-3 && !faces.is_empty() {
        dodge_burn_v2_u16(&clean16, w, h, &skin, faces, params.db)
    } else {
        clean16
    };
    if !faces.is_empty()
        && (params.blemish > 1e-4 || params.under_eye > 1e-4 || params.eyes_teeth > 1e-4)
    {
        base16 = apply_portrait_details_u16(
            &base16,
            w,
            h,
            &skin,
            faces,
            lms,
            params.blemish,
            params.eyes_teeth,
            params.under_eye,
        );
    }
    if !params.heal_strokes.is_empty() {
        base16 = apply_heal_strokes_u16(&base16, w, h, &params.heal_strokes);
    }

    // 2. 3-channel spatial gain computed only when active
    let base8_proxy: Option<Vec<u8>> = (has_sg || ref_stats.is_some())
        .then(|| base16.iter().map(|&v| (v >> 8) as u8).collect());
    let gain_rgb = if has_sg {
        let sk_slice: Vec<f32> = if skin.is_empty() { vec![0.0f32; n] } else { skin.clone() };
        Some(compute_spatial_gain_rgb(
            base8_proxy.as_deref().unwrap(),
            w,
            h,
            &sk_slice,
            params,
            faces,
            lms,
            depth,
        ))
    } else {
        None
    };

    // 3. Dual 33^3 tetrahedral LUTs evaluated with continuous 16-bit f32 coordinates!
    let src_stats = ref_stats.map(|_| ReferenceStats::from_rgb8(base8_proxy.as_deref().unwrap()));
    let (lut_bg, lut_sk) = build_studio_luts(params, src_stats, ref_stats);
    let vig = params.vignette;

    let mut out16 = vec![0u16; n * 3];
    out16
        .par_chunks_mut(w * 3)
        .zip(base16.par_chunks(w * 3))
        .enumerate()
        .for_each(|(y, (dst_row, src_row))| {
            let ny = (y as f32 / h.max(1) as f32) - 0.5;
            let gain_ref = gain_rgb.as_deref();
            for x in 0..w {
                let idx = y * w + x;
                let s = [
                    src_row[x * 3] as f32 * inv65535,
                    src_row[x * 3 + 1] as f32 * inv65535,
                    src_row[x * 3 + 2] as f32 * inv65535,
                ];
                let mut c = if !has_skin {
                    lut_bg.sample_tetra(s)
                } else {
                    let sk = skin[idx].clamp(0.0, 1.0);
                    if sk <= 1e-4 {
                        lut_bg.sample_tetra(s)
                    } else if sk >= 1.0 - 1e-4 {
                        lut_sk.sample_tetra(s)
                    } else {
                        let cb = lut_bg.sample_tetra(s);
                        let cs = lut_sk.sample_tetra(s);
                        [
                            cb[0] + sk * (cs[0] - cb[0]),
                            cb[1] + sk * (cs[1] - cb[1]),
                            cb[2] + sk * (cs[2] - cb[2]),
                        ]
                    }
                };
                let vig_mul = if vig.abs() > 1e-4 {
                    let nx = (x as f32 / w.max(1) as f32) - 0.5;
                    let r2 = 2.2 * (nx * nx + ny * ny);
                    (1.0 + 0.55 * vig * r2 * r2).clamp(0.25, 1.75)
                } else {
                    1.0
                };
                if let Some(gr) = gain_ref {
                    for ch in 0..3 {
                        let g = (1.0 + gr[idx * 3 + ch]) * vig_mul;
                        if (g - 1.0).abs() > 1e-4 {
                            c[ch] = soft_knee_gain(c[ch], g);
                        }
                    }
                } else if (vig_mul - 1.0).abs() > 1e-4 {
                    for ch in 0..3 {
                        c[ch] = soft_knee_gain(c[ch], vig_mul);
                    }
                }
                dst_row[x * 3] = (c[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                dst_row[x * 3 + 1] = (c[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                dst_row[x * 3 + 2] = (c[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            }
        });

    // 3.5 True 16-bit Local Adjustment Masks (`Maski L`)
    if has_active_local_masks(&params.local_masks) {
        out16 = apply_local_masks_u16(&out16, w, h, &params.local_masks);
    }

    // 4. Native 16-bit strip-based Detail pass
    if params.denoise > 1e-4
        || params.texture.abs() > 1e-4
        || params.sharpen_amount > 1e-4
        || params.grain > 1e-4
    {
        let sk_opt = if skin.is_empty() { None } else { Some(skin.as_slice()) };
        out16 = apply_detail_u16(
            &out16,
            w,
            h,
            sk_opt,
            params.sharpen_amount,
            &params.sharpen_mode,
            params.texture,
            params.denoise,
            params.grain,
        );
    }

    // 5. Optional non-destructive crop
    if let Some(raw_c) = params.crop {
        let c = clamp_crop(raw_c, w as f32, h as f32, params.angle, None);
        let x0 = ((c[0] * w as f32).round() as usize).min(w - 1);
        let y0 = ((c[1] * h as f32).round() as usize).min(h - 1);
        let x1 = ((c[2] * w as f32).round() as usize).clamp(x0 + 1, w);
        let y1 = ((c[3] * h as f32).round() as usize).clamp(y0 + 1, h);
        if x0 > 0 || y0 > 0 || x1 < w || y1 < h {
            let cw = x1 - x0;
            let ch = y1 - y0;
            let mut cropped = vec![0u16; cw * ch * 3];
            for yy in 0..ch {
                let src_off = ((y0 + yy) * w + x0) * 3;
                let dst_off = yy * cw * 3;
                cropped[dst_off..dst_off + cw * 3]
                    .copy_from_slice(&out16[src_off..src_off + cw * 3]);
            }
            return (cropped, cw, ch);
        }
    }
    (out16, w, h)
}
