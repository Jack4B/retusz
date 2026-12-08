//! Asynchronous Latest-Wins Full-Resolution Render Worker (`retusz-app` v1.3).
//!
//! Architecture designed specifically for silky-smooth 60–144 FPS sliders with ZERO blur on Intel iGPU:
//! - Runs ALL image processing off the UI thread (`eframe` never blocks when dragging sliders!)
//! - **Latest-Wins queue**: if the user moves a slider 10 times while a frame is in flight,
//!   intermediate stale jobs are overwritten in-place — zero lag buildup, zero queued stale frames!
//! - **Full crisp preview resolution ALWAYS** (removes the blurry 768px nearest-neighbor drag proxy
//!   and eliminates DX12 texture destroy/recreate thrashing on Intel iGPU!).
//! - **4-stage worker-private cache**:
//!   1. `skin` (`rotate`/`flip`/`mask_strokes`)
//!   2. `base` (`optics`, `object_removals`, `db`, `blemish`, `under_eye`, `eyes_teeth`, `heal_strokes`)
//!   3. `relight_prep` (`RelightPrepCache`: 17-pass `subject_mask` + `l_star` + `rgb01` reused across Plastyka 3D / Light X/Y / BG Exposure drags!)
//!   4. `spatial_gain` (`clarity`, `plastic`, `light_x/y`, `bg_exposure`, `strokes`, `deshine`, `mixed_light`, `skin_even`)
//! - Builds `egui::ColorImage` directly on the worker thread (zero UI-thread RGB->RGBA copy!) and calls
//!   `egui::Context::request_repaint()` immediately when the finished frame lands in the channel.
//! Author: Jack4B.

use eframe::egui;
use rayon::prelude::*;
use retusz_ai::faces::FaceDetection;
use retusz_core::detail::apply_detail_u8;
use retusz_core::dnb::{apply_mask_strokes, dodge_burn_v2, FaceBox};
use retusz_core::histo::{compute_histogram_rgba_strided, compute_histogram_strided, Histogram};
use retusz_core::inpaint::apply_object_removals_u8;
use retusz_core::masks::{
    apply_local_masks_u8, apply_mask_rubylith_u8, has_active_local_masks,
};
use retusz_core::optics::{
    apply_lens_optics_u8, apply_orientation_rgb, apply_orientation_scalar, has_lens_optics,
    has_orientation_change, transform_faces, transform_landmarks,
};
use retusz_core::params::Params;
use retusz_core::pipeline::{
    build_studio_luts_grid, compute_spatial_gain_rgb_cached, has_spatial_gain, ReferenceStats,
    RelightPrepCache,
};
use retusz_core::skin_physics::{
    apply_heal_strokes_u8, apply_portrait_details_u8, Landmarks5,
};
use retusz_gpu::{
    render_studio_dual_lut_cpu, render_studio_dual_lut_rgba_cpu, GpuPhotoSession, GpuRenderer,
    StudioFrameOpts,
};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Immutable photo preview payload shared cheaply via `Arc` between UI thread and RenderWorker.
#[derive(Debug, Clone)]
pub struct PhotoContext {
    pub photo_gen: u64,
    pub w: usize,
    pub h: usize,
    pub rgb8: Vec<u8>,
    pub skin_full: Vec<f32>,
    pub depth: Vec<f32>,
    pub faces: Vec<FaceDetection>,
}

/// Self-contained render request submitted from UI thread (Latest-Wins).
pub struct RenderJob {
    pub gen_id: u64,
    pub photo: Arc<PhotoContext>,
    pub params: Params,
    pub ref_stats: Option<ReferenceStats>,
    pub show_clip: bool,
    pub show_mask: bool,
    pub selected_mask_idx: Option<usize>,
    pub show_local_mask_overlay: bool,
    pub local_masks_tool_active: bool,
    /// `true` during active slider drag (crisp full resolution + fast 17³ LUT + strided histogram);
    /// `false` on release / button click / initial open (33³ LUT + full Detail + Vectorscope).
    pub interactive: bool,
    pub device_mode: String,
}

/// Completed frame ready for instant zero-copy `tex_res.set(res.image, LINEAR)` on UI thread.
pub struct RenderResult {
    pub gen_id: u64,
    pub photo_gen: u64,
    pub w: usize,
    pub h: usize,
    pub image: egui::ColorImage,
    pub histo: Histogram,
    pub vectorscope: Option<Vec<(f32, f32)>>,
    pub render_ms: f64,
    #[allow(dead_code)]
    pub interactive: bool,
}

struct SharedSlot {
    pending: Option<RenderJob>,
    shutdown: bool,
}

pub struct RenderWorker {
    slot: Arc<(Mutex<SharedSlot>, Condvar)>,
    result_rx: Receiver<RenderResult>,
    egui_ctx: Arc<Mutex<Option<egui::Context>>>,
    pub gpu_label: String,
}

impl RenderWorker {
    pub fn spawn() -> Self {
        let gpu = GpuRenderer::try_new();
        let gpu_label = gpu
            .as_ref()
            .map(|g| format!("Hybryda CPU+GPU ({})", g.adapter_name))
            .unwrap_or_else(|| "CPU (Rayon SIMD)".to_string());

        let slot = Arc::new((
            Mutex::new(SharedSlot {
                pending: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (res_tx, result_rx) = mpsc::channel::<RenderResult>();
        let egui_ctx: Arc<Mutex<Option<egui::Context>>> = Arc::new(Mutex::new(None));

        let slot_bg = Arc::clone(&slot);
        let ctx_bg = Arc::clone(&egui_ctx);
        std::thread::Builder::new()
            .name("retusz-render-worker".into())
            .spawn(move || {
                worker_loop(slot_bg, res_tx, ctx_bg, gpu);
            })
            .expect("spawn retusz-render-worker");

        Self {
            slot,
            result_rx,
            egui_ctx,
            gpu_label,
        }
    }

    pub fn set_egui_ctx(&self, ctx: egui::Context) {
        if let Ok(mut guard) = self.egui_ctx.lock() {
            if guard.is_none() {
                *guard = Some(ctx);
            }
        }
    }

    /// Submit a Latest-Wins render job (never blocks, overwrites any unstarted older job!).
    pub fn submit(&self, job: RenderJob) {
        let (lock, cv) = &*self.slot;
        if let Ok(mut guard) = lock.lock() {
            guard.pending = Some(job);
            cv.notify_one();
        }
    }

    /// Drain all finished frames and return ONLY the newest one (dropping any superseded frames).
    pub fn drain_latest(&self) -> Option<RenderResult> {
        let mut latest = None;
        while let Ok(res) = self.result_rx.try_recv() {
            latest = Some(res);
        }
        latest
    }
}

impl Drop for RenderWorker {
    fn drop(&mut self) {
        let (lock, cv) = &*self.slot;
        if let Ok(mut guard) = lock.lock() {
            guard.shutdown = true;
            guard.pending = None;
            cv.notify_one();
        }
    }
}

/// Worker-private 4-stage cache (never shared across threads -> zero lock contention!).
struct WorkerCache {
    skin_sig: u64,
    skin: Vec<f32>,
    base_sig: u64,
    base_dims: (usize, usize),
    base_rgb8: Vec<u8>,
    relight_sig: u64,
    relight_prep: Option<RelightPrepCache>,
    gain_sig: u64,
    gain_rgb: Vec<f32>,
    gpu_session: Option<GpuPhotoSession>,
}

impl Default for WorkerCache {
    fn default() -> Self {
        Self {
            skin_sig: 0,
            skin: Vec::new(),
            base_sig: 0,
            base_dims: (0, 0),
            base_rgb8: Vec::new(),
            relight_sig: 0,
            relight_prep: None,
            gain_sig: 0,
            gain_rgb: Vec::new(),
            gpu_session: None,
        }
    }
}

fn stage_signatures(photo_gen: u64, p: &Params) -> (u64, u64, u64, u64) {
    let mut h_skin = DefaultHasher::new();
    photo_gen.hash(&mut h_skin);
    p.rotate_90.hash(&mut h_skin);
    p.flip_h.hash(&mut h_skin);
    p.flip_v.hash(&mut h_skin);
    p.mask_strokes.len().hash(&mut h_skin);
    if !p.mask_strokes.is_empty() {
        if let Ok(s) = serde_json::to_string(&p.mask_strokes) {
            s.hash(&mut h_skin);
        }
    }
    let skin_sig = h_skin.finish();

    let mut h_base = DefaultHasher::new();
    skin_sig.hash(&mut h_base);
    p.lens_distortion.to_bits().hash(&mut h_base);
    p.lens_ca_red.to_bits().hash(&mut h_base);
    p.lens_ca_blue.to_bits().hash(&mut h_base);
    p.lens_defringe.to_bits().hash(&mut h_base);
    p.db.to_bits().hash(&mut h_base);
    p.blemish.to_bits().hash(&mut h_base);
    p.under_eye.to_bits().hash(&mut h_base);
    p.eyes_teeth.to_bits().hash(&mut h_base);
    if !p.heal_strokes.is_empty() {
        if let Ok(s) = serde_json::to_string(&p.heal_strokes) {
            s.hash(&mut h_base);
        }
    }
    if !p.object_removals.is_empty() {
        if let Ok(s) = serde_json::to_string(&p.object_removals) {
            s.hash(&mut h_base);
        }
    }
    let base_sig = h_base.finish();

    // RelightPrepCache depends ONLY on `base_sig` (and `skin_sig` + orientation, already mixed into `base_sig`).
    let relight_sig = base_sig;

    let mut h_gain = DefaultHasher::new();
    base_sig.hash(&mut h_gain);
    p.clarity.to_bits().hash(&mut h_gain);
    p.plastic.to_bits().hash(&mut h_gain);
    p.light_x.to_bits().hash(&mut h_gain);
    p.light_y.to_bits().hash(&mut h_gain);
    p.bg_exposure.to_bits().hash(&mut h_gain);
    p.deshine.to_bits().hash(&mut h_gain);
    p.mixed_light.to_bits().hash(&mut h_gain);
    p.skin_even.to_bits().hash(&mut h_gain);
    if let Some(la) = p.light_angle {
        la.to_bits().hash(&mut h_gain);
    }
    if !p.strokes.is_empty() {
        if let Ok(s) = serde_json::to_string(&p.strokes) {
            s.hash(&mut h_gain);
        }
    }
    (skin_sig, base_sig, relight_sig, h_gain.finish())
}

/// Convert RGB8 buffer directly into `egui::ColorImage` in parallel across CPU cores (< 1 ms at 1440×960).
fn rgb8_to_color_image_par(rgb8: &[u8], w: usize, h: usize) -> egui::ColorImage {
    let mut pixels = vec![egui::Color32::BLACK; w * h];
    pixels
        .par_iter_mut()
        .zip(rgb8.par_chunks_exact(3))
        .for_each(|(dst, s)| {
            *dst = egui::Color32::from_rgb(s[0], s[1], s[2]);
        });
    egui::ColorImage {
        size: [w, h],
        pixels,
    }
}

/// Convert RGBA8 buffer directly into `egui::ColorImage` in parallel across CPU cores.
fn rgba8_to_color_image_par(rgba8: &[u8], w: usize, h: usize) -> egui::ColorImage {
    let mut pixels = vec![egui::Color32::BLACK; w * h];
    pixels
        .par_iter_mut()
        .zip(rgba8.par_chunks_exact(4))
        .for_each(|(dst, s)| {
            *dst = egui::Color32::from_rgba_unmultiplied(s[0], s[1], s[2], s[3]);
        });
    egui::ColorImage {
        size: [w, h],
        pixels,
    }
}

fn execute_job(
    job: RenderJob,
    cache: &mut WorkerCache,
    gpu: Option<&GpuRenderer>,
) -> RenderResult {
    let t0 = Instant::now();
    let photo = &job.photo;
    let params = &job.params;
    let (raw_w, raw_h) = (photo.w, photo.h);
    let orient_chg = has_orientation_change(params);
    let (sw, sh) = if orient_chg && (params.rotate_90 % 2 == 1) {
        (raw_h, raw_w)
    } else {
        (raw_w, raw_h)
    };

    let raw_boxes: Vec<FaceBox> = photo.faces.iter().map(|f| f.box_px).collect();
    let raw_lms: Vec<Landmarks5> = photo.faces.iter().map(|f| f.landmarks).collect();
    let boxes = if orient_chg {
        transform_faces(
            &raw_boxes,
            raw_w,
            raw_h,
            params.rotate_90,
            params.flip_h,
            params.flip_v,
        )
    } else {
        raw_boxes
    };
    let lms = if orient_chg {
        transform_landmarks(
            &raw_lms,
            raw_w,
            raw_h,
            params.rotate_90,
            params.flip_h,
            params.flip_v,
        )
    } else {
        raw_lms
    };
    let lms_opt = if lms.is_empty() {
        None
    } else {
        Some(lms.as_slice())
    };

    let (skin_sig, base_sig, relight_sig, gain_sig) = stage_signatures(photo.photo_gen, params);

    let mut skin_changed = false;
    let mut base_changed = false;
    let mut gain_changed = false;

    // ── Stage 1: Skin Mask Cache ──
    if cache.skin_sig != skin_sig || cache.skin.len() != sw * sh {
        let sk_oriented = if orient_chg {
            apply_orientation_scalar(
                &photo.skin_full,
                raw_w,
                raw_h,
                params.rotate_90,
                params.flip_h,
                params.flip_v,
            )
            .0
        } else {
            photo.skin_full.clone()
        };
        cache.skin = if !params.mask_strokes.is_empty() {
            let ref_rgb = if orient_chg {
                apply_orientation_rgb(
                    &photo.rgb8,
                    raw_w,
                    raw_h,
                    params.rotate_90,
                    params.flip_h,
                    params.flip_v,
                )
                .0
            } else {
                photo.rgb8.clone()
            };
            apply_mask_strokes(&sk_oriented, sw, sh, &params.mask_strokes, Some(&ref_rgb))
        } else {
            sk_oriented
        };
        cache.skin_sig = skin_sig;
        skin_changed = true;
    }

    // ── Stage 2: Base Frame Cache (Orientation + Optics + Object Removal + D&B + Portrait Details + Heal) ──
    if cache.base_sig != base_sig
        || cache.base_dims != (sw, sh)
        || cache.base_rgb8.len() != sw * sh * 3
    {
        let mut oriented = if orient_chg {
            apply_orientation_rgb(
                &photo.rgb8,
                raw_w,
                raw_h,
                params.rotate_90,
                params.flip_h,
                params.flip_v,
            )
            .0
        } else {
            photo.rgb8.clone()
        };
        if has_lens_optics(params) {
            oriented = apply_lens_optics_u8(&oriented, sw, sh, params);
        }
        let clean = if !params.object_removals.is_empty() {
            apply_object_removals_u8(&oriented, sw, sh, &params.object_removals)
        } else {
            oriented
        };
        let mut base = if params.db > 1e-3 && !boxes.is_empty() {
            dodge_burn_v2(&clean, sw, sh, &cache.skin, &boxes, params.db)
        } else {
            clean
        };
        if !boxes.is_empty()
            && (params.blemish > 1e-4 || params.under_eye > 1e-4 || params.eyes_teeth > 1e-4)
        {
            base = apply_portrait_details_u8(
                &base,
                sw,
                sh,
                &cache.skin,
                &boxes,
                lms_opt,
                params.blemish,
                params.eyes_teeth,
                params.under_eye,
            );
        }
        if !params.heal_strokes.is_empty() {
            base = apply_heal_strokes_u8(&base, sw, sh, &params.heal_strokes);
        }
        cache.base_rgb8 = base;
        cache.base_dims = (sw, sh);
        cache.base_sig = base_sig;
        cache.relight_prep = None;
        cache.relight_sig = 0;
        base_changed = true;
    }

    // ── Stage 3 & 4: RelightPrepCache + 3-Channel Spatial Gain Cache ──
    let depth_oriented = if photo.depth.len() == raw_w * raw_h && orient_chg {
        Some(
            apply_orientation_scalar(
                &photo.depth,
                raw_w,
                raw_h,
                params.rotate_90,
                params.flip_h,
                params.flip_v,
            )
            .0,
        )
    } else {
        None
    };
    let depth_opt = if let Some(ref d) = depth_oriented {
        Some(d.as_slice())
    } else if !orient_chg && photo.depth.len() == sw * sh {
        Some(photo.depth.as_slice())
    } else {
        None
    };

    let has_sg = has_spatial_gain(params, depth_opt.is_some());
    if cache.gain_sig != gain_sig {
        cache.gain_rgb = if has_sg {
            let need_relight =
                (params.plastic > 1e-3 || params.bg_exposure.abs() > 1e-3) && depth_opt.is_some();
            if need_relight && (cache.relight_sig != relight_sig || cache.relight_prep.is_none()) {
                cache.relight_prep = Some(RelightPrepCache::build(
                    &cache.base_rgb8,
                    sw,
                    sh,
                    &cache.skin,
                    &boxes,
                    depth_opt.unwrap(),
                ));
                cache.relight_sig = relight_sig;
            }
            compute_spatial_gain_rgb_cached(
                &cache.base_rgb8,
                sw,
                sh,
                &cache.skin,
                params,
                &boxes,
                lms_opt,
                depth_opt,
                cache.relight_prep.as_ref(),
            )
        } else {
            Vec::new()
        };
        cache.gain_sig = gain_sig;
        gain_changed = true;
    }

    let (gw, gh) = if has_sg && cache.gain_rgb.len() == sw * sh * 3 {
        (sw, sh)
    } else {
        (0, 0)
    };

    // ── Stage 5: Dual LUT Grid (17³ during active drag = ~0.3ms, 33³ on settle = ~1.8ms) ──
    let lut_n = if job.interactive { 17 } else { 33 };
    let src_stats = job
        .ref_stats
        .map(|_| ReferenceStats::from_rgb8(&cache.base_rgb8));
    let (lut_bg, lut_sk) = build_studio_luts_grid(params, src_stats, job.ref_stats, lut_n);

    let frame_opts = StudioFrameOpts {
        vignette: params.vignette,
        show_clip: job.show_clip,
        show_mask: job.show_mask,
    };

    let has_local_masks = has_active_local_masks(&params.local_masks);
    let has_rubylith = job.local_masks_tool_active
        && job.show_local_mask_overlay
        && job
            .selected_mask_idx
            .and_then(|i| params.local_masks.get(i))
            .is_some();
    let has_detail = !job.interactive
        && (params.denoise > 1e-4
            || params.texture.abs() > 1e-4
            || params.sharpen_amount > 1e-4
            || params.grain > 1e-4);
    let use_wgpu_compute = !job.interactive && job.device_mode == "gpu" && gpu.is_some();

    // Ultra-fast direct RGBA8 path when no post-LUT RGB8 stages are needed:
    // ZERO RGB8 allocation, ZERO extra pass, full crisp resolution at 60–144 FPS!
    if !has_local_masks && !has_rubylith && !has_detail && !use_wgpu_compute {
        let rgba8 = render_studio_dual_lut_rgba_cpu(
            &cache.base_rgb8,
            sw,
            sh,
            &lut_bg,
            &lut_sk,
            &cache.skin,
            sw,
            sh,
            &cache.gain_rgb,
            gw,
            gh,
            frame_opts,
        );
        let histo = compute_histogram_rgba_strided(&rgba8, if job.interactive { 2 } else { 1 });
        let vectorscope = if !job.interactive {
            Some(compute_vectorscope_rgba(&rgba8, &cache.skin, &boxes, sw, sh))
        } else {
            None
        };
        let image = rgba8_to_color_image_par(&rgba8, sw, sh);
        return RenderResult {
            gen_id: job.gen_id,
            photo_gen: photo.photo_gen,
            w: sw,
            h: sh,
            image,
            histo,
            vectorscope,
            render_ms: t0.elapsed().as_secs_f64() * 1000.0,
            interactive: job.interactive,
        };
    }

    // Standard full-pipeline RGB8 path (Local Masks / Rubylith / Detail / explicit wgpu compute)
    let mut px = if use_wgpu_compute {
        let gpu_ref = gpu.unwrap();
        let can_reuse = cache.gpu_session.as_ref().is_some_and(|s| {
            s.w == sw
                && s.h == sh
                && s.mask_w == sw
                && s.mask_h == sh
                && s.gain_w == gw
                && s.gain_h == gh
        });
        if can_reuse {
            let s = cache.gpu_session.as_ref().unwrap();
            if base_changed {
                s.update_source_same_size(&cache.base_rgb8);
            }
            if skin_changed || gain_changed {
                s.update_spatial_same_size(
                    if skin_changed { Some(&cache.skin) } else { None },
                    if gain_changed && has_sg {
                        Some(&cache.gain_rgb)
                    } else {
                        None
                    },
                );
            }
            s.update_luts(&lut_bg, &lut_sk);
            s.dispatch(frame_opts)
        } else {
            let s = gpu_ref.create_session(
                &cache.base_rgb8,
                sw,
                sh,
                &lut_bg,
                &lut_sk,
                &cache.skin,
                sw,
                sh,
                &cache.gain_rgb,
                gw,
                gh,
            );
            let out_gpu = s.dispatch(frame_opts);
            cache.gpu_session = Some(s);
            out_gpu
        }
    } else {
        render_studio_dual_lut_cpu(
            &cache.base_rgb8,
            sw,
            sh,
            &lut_bg,
            &lut_sk,
            &cache.skin,
            sw,
            sh,
            &cache.gain_rgb,
            gw,
            gh,
            frame_opts,
        )
    };

    if has_local_masks {
        px = apply_local_masks_u8(&px, sw, sh, &params.local_masks);
    }

    if has_detail {
        px = apply_detail_u8(
            &px,
            sw,
            sh,
            Some(&cache.skin),
            params.sharpen_amount,
            &params.sharpen_mode,
            params.texture,
            params.denoise,
            params.grain,
        );
    }

    let histo = compute_histogram_strided(&px, if job.interactive { 2 } else { 1 });
    let vectorscope = if !job.interactive {
        Some(compute_vectorscope_rgb(&px, &cache.skin, &boxes, sw, sh))
    } else {
        None
    };

    if has_rubylith {
        if let Some(mask) = job
            .selected_mask_idx
            .and_then(|i| params.local_masks.get(i))
        {
            apply_mask_rubylith_u8(&mut px, sw, sh, mask);
        }
    }

    let image = rgb8_to_color_image_par(&px, sw, sh);
    RenderResult {
        gen_id: job.gen_id,
        photo_gen: photo.photo_gen,
        w: sw,
        h: sh,
        image,
        histo,
        vectorscope,
        render_ms: t0.elapsed().as_secs_f64() * 1000.0,
        interactive: job.interactive,
    }
}

fn compute_vectorscope_rgb(
    px: &[u8],
    skin: &[f32],
    boxes: &[FaceBox],
    sw: usize,
    sh: usize,
) -> Vec<(f32, f32)> {
    let mut pts = Vec::with_capacity(512);
    let step = ((sw * sh) / 500).max(1);
    let mut i = 0usize;
    while i < sw * sh {
        if skin.get(i).copied().unwrap_or(0.0) > 0.35 || boxes.is_empty() {
            let lin = retusz_core::color::srgb_to_lin([
                px[i * 3] as f32 / 255.0,
                px[i * 3 + 1] as f32 / 255.0,
                px[i * 3 + 2] as f32 / 255.0,
            ]);
            let ok = retusz_core::tone::lin_to_oklab(lin);
            pts.push((ok[1], ok[2]));
        }
        i += step;
    }
    pts
}

fn compute_vectorscope_rgba(
    px: &[u8],
    skin: &[f32],
    boxes: &[FaceBox],
    sw: usize,
    sh: usize,
) -> Vec<(f32, f32)> {
    let mut pts = Vec::with_capacity(512);
    let step = ((sw * sh) / 500).max(1);
    let mut i = 0usize;
    while i < sw * sh {
        if skin.get(i).copied().unwrap_or(0.0) > 0.35 || boxes.is_empty() {
            let lin = retusz_core::color::srgb_to_lin([
                px[i * 4] as f32 / 255.0,
                px[i * 4 + 1] as f32 / 255.0,
                px[i * 4 + 2] as f32 / 255.0,
            ]);
            let ok = retusz_core::tone::lin_to_oklab(lin);
            pts.push((ok[1], ok[2]));
        }
        i += step;
    }
    pts
}

fn worker_loop(
    slot: Arc<(Mutex<SharedSlot>, Condvar)>,
    res_tx: Sender<RenderResult>,
    egui_ctx: Arc<Mutex<Option<egui::Context>>>,
    gpu: Option<GpuRenderer>,
) {
    let mut cache = WorkerCache::default();
    let (lock, cv) = &*slot;
    loop {
        let job = {
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(_) => break,
            };
            while guard.pending.is_none() && !guard.shutdown {
                guard = match cv.wait(guard) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            if guard.shutdown {
                break;
            }
            guard.pending.take().unwrap()
        };

        let result = execute_job(job, &mut cache, gpu.as_ref());
        if res_tx.send(result).is_err() {
            break;
        }
        if let Ok(guard) = egui_ctx.lock() {
            if let Some(ref ctx) = *guard {
                ctx.request_repaint();
            }
        }
    }
}
