//! Core Studio application state (`retusz-app` v1.1):
//! - Hybrid CPU (Rayon SIMD) + GPU (egui display / optional wgpu compute) engine optimized for Intel iGPU
//! - 3-level render cache (`skin` + `base` + `spatial_gain`) + 768px/17³ interactive drag proxy -> 33³ full-res settle
//! - Non-blocking background thumbnail loader for Library & Edycja bottom filmstrip carousel (`F6`)
//! - 100% Python v0.9.x database compatibility (`settings.json`, `retusz-seria.json`, `*.retusz.json`, per-photo references)
//! - Content-Aware Object Removal (`Obiekt O`), ColorChecker 24, Snapshots A/B, Named History & Selective Copy.
//! Author: Jack4B.

use eframe::egui;
use retusz_ai::depth::depth_luma_fallback;
use retusz_ai::faces::{detect_faces_fallback, FaceDetection};
use retusz_core::bgu::{fit_bgu, PreviewCache};
use retusz_core::colorchecker::{calibrate_from_patches, calibrate_from_quad, ChartReport};
use retusz_core::cube_lut::load_cube_lut_cached;
use retusz_core::curve::ToneCurve;
use retusz_core::dnb::{apply_mask_strokes, dodge_burn_v2, skin_mask, FaceBox};
use retusz_core::export::{export_batch_parallel, export_photo, ExportOptions};
use retusz_core::histo::{compute_histogram, Histogram};
use retusz_core::inpaint::{
    apply_object_removals_u8, InpaintMode, ObjectRemovalOp, ObjectShape,
};
use retusz_core::masks::{
    apply_local_masks_u8, apply_mask_rubylith_u8, has_active_local_masks, LocalMask,
};
use retusz_core::optics::{
    apply_lens_optics_u8, apply_orientation_rgb, apply_orientation_scalar, has_lens_optics,
    has_orientation_change, transform_faces, transform_landmarks,
};
use retusz_core::params::{
    builtin_presets, BrushStroke, CopyGroups, HealStroke, MaskStroke, Params, Preset, Snapshot,
    TransferParams,
};
use retusz_core::pipeline::{
    build_studio_luts_grid, compute_spatial_gain_rgb, has_spatial_gain, render_photo_u16,
    ReferenceStats,
};
use retusz_core::settings::{canonical_clean, Settings};
use retusz_core::sidecar::{list_images_in_dir, oklab_signature, Series};
use retusz_core::skin_physics::{
    apply_heal_strokes_u8, apply_portrait_details_u8, Landmarks5,
};
use retusz_core::tone::auto_tone_params;
use retusz_core::wb::{auto_wb_scene, solve_eyedropper};
use retusz_gpu::{render_studio_dual_lut_cpu, GpuPhotoSession, GpuRenderer, StudioFrameOpts};
use retusz_io::icc::{convert_u16, ColorSpace};
use retusz_io::loader::{load_photo_u16, load_preview_u8};
use retusz_io::raw::RawProfile;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppMode {
    Biblioteka,
    Edycja,
    Porownaj,
    GradingAi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanvasView {
    Wynik,
    Przed,
    PrzedPo,
    Podzial,
    ZWzorcem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalTool {
    None,
    Crop,         // Kadr (C)
    Heal,         // Usuń skazę (Q)
    ObjectRemove, // Usuń obiekt AI (O)
    Brush,        // Pędzel D&B (K)
    WbDrop,       // Pipeta WB (W)
    MaskAi,       // Maska AI (M)
    LocalMasks,   // Maski lokalne: Gradient / Radialna (L)
    ColorChecker, // Kalibracja ColorChecker 24 (4 narożniki)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectSelectKind {
    Brush,
    Lasso,
    Rect,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmartCollection {
    All,
    Picked,
    Unflagged,
    Rejected,
    Rated3Plus,
    Edited,
    CustomRef,
}

#[derive(Debug, Clone)]
pub struct HistoryEntry {
    pub label: String,
    pub params: Params,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct LoadedPreview {
    pub path: PathBuf,
    pub w: usize,
    pub h: usize,
    pub rgb8: Vec<u8>,
    pub is_raw: bool,
    pub camera_label: String,
    pub exif_shooting: String,
    pub exif_camera: String,
    pub exif_date: Option<String>,
}

/// Downsampled interactive drag proxy (<= 768px) for guaranteed 60-150 FPS slider response on Intel iGPU.
#[derive(Debug, Clone)]
pub struct DragProxy {
    pub w: usize,
    pub h: usize,
    pub rgb8: Vec<u8>,
    pub skin_full: Vec<f32>,
    pub depth: Vec<f32>,
    pub faces: Vec<FaceDetection>,
}

/// Background decoded thumbnail payload sent from worker thread to UI thread.
pub struct DecodedThumb {
    pub path: PathBuf,
    pub w: usize,
    pub h: usize,
    pub rgb8: Vec<u8>,
}

fn downsample_rgb8_box(src: &[u8], w: usize, h: usize, max_side: usize) -> (Vec<u8>, usize, usize) {
    if w.max(h) <= max_side || w == 0 || h == 0 {
        return (src.to_vec(), w, h);
    }
    let sc = max_side as f32 / w.max(h) as f32;
    let nw = ((w as f32 * sc).round() as usize).max(16);
    let nh = ((h as f32 * sc).round() as usize).max(16);
    let mut out = vec![0u8; nw * nh * 3];
    for y in 0..nh {
        let sy = ((y as f32 + 0.5) * h as f32 / nh as f32).min((h - 1) as f32) as usize;
        for x in 0..nw {
            let sx = ((x as f32 + 0.5) * w as f32 / nw as f32).min((w - 1) as f32) as usize;
            let si = (sy * w + sx) * 3;
            let di = (y * nw + x) * 3;
            out[di] = src[si];
            out[di + 1] = src[si + 1];
            out[di + 2] = src[si + 2];
        }
    }
    (out, nw, nh)
}

fn downsample_f32(src: &[f32], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    if src.len() != w * h || (w == nw && h == nh) {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; nw * nh];
    for y in 0..nh {
        let sy = (y * h) / nh;
        for x in 0..nw {
            let sx = (x * w) / nw;
            out[y * nw + x] = src[sy * w + sx];
        }
    }
    out
}

pub struct RetuszStudioApp {
    // Workspace & Navigation
    pub mode: AppMode,
    pub focus_mode: bool,
    pub show_left_panel: bool,
    pub show_filmstrip: bool,
    pub fullscreen: bool,
    pub settings: Settings,
    pub series: Option<Series>,
    pub workspace_folders: Vec<(PathBuf, usize)>,
    pub photos: Vec<PathBuf>,
    pub idx: usize,
    pub compare_idx: Option<usize>,

    // Library filtering & asynchronous non-blocking thumbnail worker
    pub smart_filter: SmartCollection,
    pub lib_search: String,
    pub lib_cols: usize,
    pub thumb_cache: HashMap<PathBuf, egui::TextureHandle>,
    pub thumb_pending: HashSet<PathBuf>,
    pub thumb_tx: Sender<(PathBuf, RawProfile)>,
    pub thumb_rx: Receiver<DecodedThumb>,

    // Active Photo & Cached Analysis (Full + Interactive 768px Proxy)
    pub src: Option<LoadedPreview>,
    pub proxy: Option<DragProxy>,
    pub faces: Vec<FaceDetection>,
    pub skin_mask_full: Vec<f32>,
    pub depth_map: Vec<f32>,
    pub res_rgb8: Vec<u8>,
    pub res_w: usize,
    pub res_h: usize,
    pub skin_vectorscope: Vec<(f32, f32)>,

    // Reference matching (per-photo accurate cache!)
    pub ref_img: Option<LoadedPreview>,
    pub ref_stats: Option<ReferenceStats>,
    pub ref_cache: HashMap<PathBuf, (LoadedPreview, ReferenceStats)>,

    // Params, Named History, Snapshots A/B, Presets (v1.2 Strength + Left Browser)
    pub params: Params,
    pub history: Vec<HistoryEntry>,
    pub history_pos: usize,
    pub snapshots: Vec<Snapshot>,
    pub new_snapshot_name: String,
    pub clipboard: Option<Params>,
    pub presets: Vec<Preset>,
    pub selected_preset: String,
    pub active_preset: Option<Preset>,
    pub preset_base_params: Option<Params>,
    pub preset_amount: f32,
    pub new_preset_name: String,
    pub show_save_preset: bool,

    // Collapsible Accordion state, Tone Curve & contextual slider hint
    pub open_sections: HashSet<String>,
    pub hsl_tab: usize,
    pub curve_channel: usize,
    pub curve_drag_idx: Option<usize>,
    pub hovered_hint: String,

    // Local Tools Drawer (C / Q / O / K / W / M / L / ColorChecker)
    pub active_tool: LocalTool,
    pub brush_mode_burn: bool,
    pub brush_size: f32,
    pub brush_strength: f32,
    pub mask_mode_sub: bool,
    pub show_mask_overlay: bool,
    pub active_stroke_pts: Vec<[f32; 2]>,

    // v1.2 Local Adjustment Masks (`Maski L` — Linear Gradient & Radial Mask)
    pub selected_mask_idx: Option<usize>,
    pub show_local_mask_overlay: bool,
    pub mask_drag_handle: Option<u8>,

    // v1.1 Content-Aware Object Removal (`Obiekt O`)
    pub obj_select_kind: ObjectSelectKind,
    pub obj_brush_size: f32,
    pub obj_dilate_px: f32,
    pub obj_mode: InpaintMode,
    pub obj_seed: u32,
    pub pending_obj_shapes: Vec<ObjectShape>,
    pub pending_rect_start: Option<[f32; 2]>,
    pub pending_rect_cur: Option<[f32; 2]>,

    // v1.1 Interactive Crop & ColorChecker 24
    pub crop_drag_start: Option<[f32; 2]>,
    pub cc_corners: Vec<[f32; 2]>,
    pub cc_report: Option<ChartReport>,

    // Canvas Viewport
    pub canvas_view: CanvasView,
    pub split_pos: f32,
    pub zoom: f32,
    pub pan: egui::Vec2,
    pub show_clip: bool,
    pub hold_original: bool,
    pub histo: Histogram,

    // Textures (updated in-place via `.set(...)`!)
    pub tex_src: Option<egui::TextureHandle>,
    pub tex_src_orient_sig: u64,
    pub tex_res: Option<egui::TextureHandle>,
    pub tex_ref: Option<egui::TextureHandle>,
    pub tex_cmp: Option<egui::TextureHandle>,

    // AI Grading Transfer (BGU)
    pub ai_orig_path: Option<PathBuf>,
    pub ai_grade_path: Option<PathBuf>,
    pub ai_params: TransferParams,
    pub ai_cache: Option<PreviewCache>,
    pub ai_res_rgb8: Vec<u8>,
    pub ai_res_dims: (usize, usize),
    pub tex_ai_res: Option<egui::TextureHandle>,

    // Dialogs
    pub show_export_dialog: bool,
    pub show_settings_dialog: bool,
    pub show_help_dialog: bool,
    pub show_copy_groups_dialog: bool,
    pub copy_groups: CopyGroups,
    pub export_opts: ExportOptions,
    pub export_all_series: bool,

    // Hybrid Engine, 3-Level Render Cache (Full & Proxy), Interactive Drag/Settle State
    pub gpu: Option<GpuRenderer>,
    pub gpu_session: Option<GpuPhotoSession>,
    pub gpu_label: String,
    pub cached_skin_sig: u64,
    pub cached_skin: Vec<f32>,
    pub cached_base_sig: u64,
    pub cached_base_dims: (usize, usize),
    pub cached_base_rgb8: Vec<u8>,
    pub cached_gain_sig: u64,
    pub cached_gain_rgb: Vec<f32>,
    pub proxy_skin_sig: u64,
    pub proxy_skin: Vec<f32>,
    pub proxy_base_sig: u64,
    pub proxy_base_dims: (usize, usize),
    pub proxy_base_rgb8: Vec<u8>,
    pub proxy_gain_sig: u64,
    pub proxy_gain_rgb: Vec<f32>,
    pub interactive_drag: bool,
    pub settle_deadline: Option<Instant>,
    pub last_render_ms: f64,
    pub dirty: bool,
    pub status: String,

    // Optional headless screenshot capture (--screenshot <path>)
    pub screenshot_out: Option<PathBuf>,
    pub screenshot_frames: u32,
}

impl RetuszStudioApp {
    pub fn new(initial_path: Option<PathBuf>, reference: Option<PathBuf>) -> Self {
        let settings = Settings::load();
        let gpu = GpuRenderer::try_new();
        let gpu_label = gpu
            .as_ref()
            .map(|g| format!("Hybryda CPU+GPU ({})", g.adapter_name))
            .unwrap_or_else(|| "CPU (Rayon SIMD)".to_string());
        let presets = Self::load_all_presets();
        let open_sections: HashSet<String> = settings.open_panels.iter().cloned().collect();
        let export_opts = settings.export.clone();
        let fullscreen = settings.window_mode == "fullscreen";

        // Spawn lightweight background thumbnail worker thread (never stalls UI!)
        let (thumb_tx, req_rx) = mpsc::channel::<(PathBuf, RawProfile)>();
        let (res_tx, thumb_rx) = mpsc::channel::<DecodedThumb>();
        std::thread::spawn(move || {
            while let Ok((path, prof)) = req_rx.recv() {
                if let Ok(th) = load_preview_u8(&path, 220, prof) {
                    if res_tx
                        .send(DecodedThumb {
                            path,
                            w: th.w,
                            h: th.h,
                            rgb8: th.rgb8,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            }
        });

        let mut app = Self {
            mode: if initial_path.as_deref().is_some_and(|p| p.is_file()) {
                AppMode::Edycja
            } else {
                AppMode::Biblioteka
            },
            focus_mode: false,
            show_left_panel: true,
            show_filmstrip: true,
            fullscreen,
            settings,
            series: None,
            workspace_folders: Vec::new(),
            photos: Vec::new(),
            idx: 0,
            compare_idx: None,
            smart_filter: SmartCollection::All,
            lib_search: String::new(),
            lib_cols: 4,
            thumb_cache: HashMap::new(),
            thumb_pending: HashSet::new(),
            thumb_tx,
            thumb_rx,
            src: None,
            proxy: None,
            faces: Vec::new(),
            skin_mask_full: Vec::new(),
            depth_map: Vec::new(),
            res_rgb8: Vec::new(),
            res_w: 0,
            res_h: 0,
            skin_vectorscope: Vec::new(),
            ref_img: None,
            ref_stats: None,
            ref_cache: HashMap::new(),
            params: Params::default(),
            history: vec![HistoryEntry {
                label: "Otwarcie zdjęcia".into(),
                params: Params::default(),
            }],
            history_pos: 0,
            snapshots: Vec::new(),
            new_snapshot_name: String::new(),
            clipboard: None,
            presets,
            selected_preset: "Portret naturalny".into(),
            active_preset: None,
            preset_base_params: None,
            preset_amount: 1.0,
            new_preset_name: String::new(),
            show_save_preset: false,
            open_sections,
            hsl_tab: 1,
            curve_channel: 0,
            curve_drag_idx: None,
            hovered_hint: "Wskazówka: dwuklik na suwaku zeruje · F7 = Presety · L = Maski · Spacja = oryginał.".into(),
            active_tool: LocalTool::None,
            brush_mode_burn: false,
            brush_size: 0.035,
            brush_strength: 0.55,
            mask_mode_sub: false,
            show_mask_overlay: false,
            active_stroke_pts: Vec::new(),
            selected_mask_idx: None,
            show_local_mask_overlay: false,
            mask_drag_handle: None,
            obj_select_kind: ObjectSelectKind::Brush,
            obj_brush_size: 0.045,
            obj_dilate_px: 4.0,
            obj_mode: InpaintMode::PatchMatch,
            obj_seed: 1,
            pending_obj_shapes: Vec::new(),
            pending_rect_start: None,
            pending_rect_cur: None,
            crop_drag_start: None,
            cc_corners: Vec::new(),
            cc_report: None,
            canvas_view: CanvasView::Wynik,
            split_pos: 0.5,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            show_clip: false,
            hold_original: false,
            histo: Histogram::default(),
            tex_src: None,
            tex_src_orient_sig: 0,
            tex_res: None,
            tex_ref: None,
            tex_cmp: None,
            ai_orig_path: None,
            ai_grade_path: None,
            ai_params: TransferParams::default(),
            ai_cache: None,
            ai_res_rgb8: Vec::new(),
            ai_res_dims: (0, 0),
            tex_ai_res: None,
            show_export_dialog: false,
            show_settings_dialog: false,
            show_help_dialog: false,
            show_copy_groups_dialog: false,
            copy_groups: CopyGroups::default(),
            export_opts,
            export_all_series: false,
            gpu,
            gpu_session: None,
            gpu_label,
            cached_skin_sig: 0,
            cached_skin: Vec::new(),
            cached_base_sig: 0,
            cached_base_dims: (0, 0),
            cached_base_rgb8: Vec::new(),
            cached_gain_sig: 0,
            cached_gain_rgb: Vec::new(),
            proxy_skin_sig: 0,
            proxy_skin: Vec::new(),
            proxy_base_sig: 0,
            proxy_base_dims: (0, 0),
            proxy_base_rgb8: Vec::new(),
            proxy_gain_sig: 0,
            proxy_gain_rgb: Vec::new(),
            interactive_drag: false,
            settle_deadline: None,
            last_render_ms: 0.0,
            dirty: false,
            status: "Retusz 1.2 (Studio Ciemniowe FOSS · Hybryda CPU+GPU) · Gotowy".into(),
            screenshot_out: None,
            screenshot_frames: 0,
        };

        app.refresh_initial_folders();

        if let Some(rp) = reference {
            app.set_series_reference(&rp);
        }
        if let Some(p) = initial_path {
            app.open_path(&p);
        } else if !app.settings.last_folder.is_empty() {
            let last = PathBuf::from(&app.settings.last_folder);
            if last.is_dir() {
                app.open_path(&last);
                app.mode = AppMode::Biblioteka;
            }
        }
        app
    }

    /// Queue a non-blocking background thumbnail decode if not yet cached or pending.
    pub fn request_thumbnail(&mut self, path: &Path) {
        if !self.thumb_cache.contains_key(path) && !self.thumb_pending.contains(path) {
            self.thumb_pending.insert(path.to_path_buf());
            let _ = self.thumb_tx.send((path.to_path_buf(), self.raw_profile()));
        }
    }

    /// Drain ready thumbnails from the background worker and upload them to egui GPU textures.
    pub fn poll_thumbnails(&mut self, ctx: &egui::Context) {
        let mut uploaded = 0usize;
        while uploaded < 6 {
            match self.thumb_rx.try_recv() {
                Ok(th) => {
                    self.thumb_pending.remove(&th.path);
                    let cimg = egui::ColorImage::from_rgb([th.w, th.h], &th.rgb8);
                    let tex = ctx.load_texture(
                        format!("th_{}", th.path.display()),
                        cimg,
                        egui::TextureOptions::LINEAR,
                    );
                    self.thumb_cache.insert(th.path, tex);
                    uploaded += 1;
                }
                Err(_) => break,
            }
        }
        if uploaded > 0 || !self.thumb_pending.is_empty() {
            ctx.request_repaint();
        }
    }

    pub fn refresh_initial_folders(&mut self) {
        let seed_dir = if !self.settings.last_folder.is_empty()
            && Path::new(&self.settings.last_folder).is_dir()
        {
            Some(PathBuf::from(&self.settings.last_folder))
        } else {
            self.settings
                .recent_folders
                .iter()
                .map(PathBuf::from)
                .find(|p| p.is_dir())
                .or_else(|| {
                    std::env::var_os("HOME")
                        .or_else(|| std::env::var_os("USERPROFILE"))
                        .map(|h| {
                            let pic = PathBuf::from(&h).join("Pictures");
                            if pic.is_dir() { pic } else { PathBuf::from(h) }
                        })
                })
        };
        if let Some(dir) = seed_dir {
            self.workspace_folders =
                Series::discover_workspace_folders(&dir, &self.settings.output_subfolder);
        }
    }

    pub fn raw_profile(&self) -> RawProfile {
        RawProfile::from_str_lossy(&self.settings.raw_profile)
    }

    pub fn engine_short_label(&self) -> &'static str {
        match self.settings.device.as_str() {
            "gpu" => "GPU wgpu",
            "cpu" => "CPU Rayon",
            _ => "Hybryda CPU+GPU",
        }
    }

    pub fn presets_dir() -> PathBuf {
        if let Some(env) = std::env::var_os("RETUSZ_HOME") {
            return PathBuf::from(env).join("presets");
        }
        let base = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
            .unwrap_or_else(|| PathBuf::from("."));
        base.join("Retusz").join("presets")
    }

    pub fn load_all_presets() -> Vec<Preset> {
        let mut list = builtin_presets();
        if let Ok(rd) = fs::read_dir(Self::presets_dir()) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("json") {
                    if let Ok(mut pr) = Preset::load_from_file(&p) {
                        pr.builtin = false;
                        list.push(pr);
                    }
                }
            }
        }
        list
    }

    /// Load or fetch cached `(LoadedPreview, ReferenceStats)` for a reference image path.
    fn load_reference_cached(&mut self, path: &Path) -> Option<(LoadedPreview, ReferenceStats)> {
        let key = canonical_clean(path);
        if let Some(cached) = self.ref_cache.get(&key) {
            return Some(cached.clone());
        }
        let loaded = load_preview_u8(path, 800, self.raw_profile()).ok()?;
        let stats = ReferenceStats::from_rgb8(&loaded.rgb8);
        let preview = LoadedPreview {
            path: key.clone(),
            w: loaded.w,
            h: loaded.h,
            rgb8: loaded.rgb8,
            is_raw: loaded.is_raw,
            camera_label: "Wzorzec".into(),
            exif_shooting: loaded.meta.shooting_summary(),
            exif_camera: loaded.meta.camera_summary(),
            exif_date: loaded.meta.date_time.clone(),
        };
        self.ref_cache.insert(key, (preview.clone(), stats));
        Some((preview, stats))
    }

    /// Synchronize active `ref_img` / `ref_stats` strictly from `Series::effective_reference_for(photo, params)`.
    /// Fixes Python DB compatibility: never leaks a stale reference from another folder or wrong photo!
    pub fn apply_effective_reference(&mut self, photo: &Path, params: &Params) {
        let eff = self
            .series
            .as_ref()
            .and_then(|s| s.effective_reference_for(photo, Some(params)).0);
        match eff {
            Some(rp) => {
                let same = self
                    .ref_img
                    .as_ref()
                    .is_some_and(|cur| canonical_clean(&cur.path) == canonical_clean(&rp));
                if !same {
                    if let Some((img, st)) = self.load_reference_cached(&rp) {
                        self.ref_img = Some(img);
                        self.ref_stats = Some(st);
                        self.tex_ref = None;
                    } else {
                        self.ref_img = None;
                        self.ref_stats = None;
                        self.tex_ref = None;
                    }
                }
            }
            None => {
                self.ref_img = None;
                self.ref_stats = None;
                self.tex_ref = None;
            }
        }
    }

    pub fn open_path(&mut self, path: &Path) {
        let folder = if path.is_dir() {
            canonical_clean(path)
        } else {
            canonical_clean(path.parent().unwrap_or_else(|| Path::new(".")))
        };
        self.settings.add_recent_folder(&folder);
        let _ = self.settings.save();
        self.workspace_folders =
            Series::discover_workspace_folders(&folder, &self.settings.output_subfolder);

        // Clear stale reference from previous folder before loading the new Series!
        self.ref_img = None;
        self.ref_stats = None;
        self.tex_ref = None;

        let ser = Series::load(&folder);
        let ser_ref_canon = ser
            .reference
            .as_ref()
            .filter(|r| r.exists())
            .map(|r| canonical_clean(r));
        self.series = Some(ser);
        self.thumb_cache.clear();
        self.thumb_pending.clear();

        // List images in folder, excluding the folder's own reference photo (identical to Python!)
        let all_files = list_images_in_dir(&folder);
        let mut files: Vec<PathBuf> = all_files
            .into_iter()
            .filter(|p| ser_ref_canon.as_ref() != Some(&canonical_clean(p)))
            .collect();
        if path.is_file() {
            let p_clean = canonical_clean(path);
            if !files.iter().any(|f| canonical_clean(f) == p_clean) {
                files.insert(0, p_clean.clone());
            }
            let pos = files
                .iter()
                .position(|f| canonical_clean(f) == p_clean)
                .unwrap_or(0);
            self.photos = files;
            self.select_photo(pos);
            self.mode = AppMode::Edycja;
        } else {
            self.photos = files;
            if !self.photos.is_empty() {
                self.select_photo(0);
            } else {
                self.src = None;
                self.proxy = None;
            }
        }
    }

    pub fn select_photo(&mut self, idx: usize) {
        if idx >= self.photos.len() {
            return;
        }
        self.idx = idx;
        let p = self.photos[idx].clone();
        let max_side = self.settings.preview_side.clamp(800, 2400) as usize;
        if let Ok(loaded) = load_preview_u8(&p, max_side, self.raw_profile()) {
            let params = self
                .series
                .as_ref()
                .map(|s| s.params_for(&p))
                .unwrap_or_default();

            // Resolve the EXACT effective reference for THIS photo (per-photo override > series > __none__)
            self.apply_effective_reference(&p, &params);

            let faces = detect_faces_fallback(&loaded.rgb8, loaded.w, loaded.h);
            let boxes: Vec<FaceBox> = faces.iter().map(|f| f.box_px).collect();
            let faces_norm: Vec<FaceBox> = boxes
                .iter()
                .map(|b| [
                    b[0] / loaded.w.max(1) as f32,
                    b[1] / loaded.h.max(1) as f32,
                    b[2] / loaded.w.max(1) as f32,
                    b[3] / loaded.h.max(1) as f32,
                ])
                .collect();
            self.skin_mask_full = if !boxes.is_empty() {
                skin_mask(&loaded.rgb8, loaded.w, loaded.h, &boxes)
            } else {
                vec![0.0f32; loaded.w * loaded.h]
            };
            self.depth_map = depth_luma_fallback(&loaded.rgb8, loaded.w, loaded.h, &faces_norm);

            // Build 768px interactive drag proxy ONCE on load (guarantees 60-150 FPS dragging!)
            let (prgb, pw, ph) = downsample_rgb8_box(&loaded.rgb8, loaded.w, loaded.h, 768);
            let pskin = downsample_f32(&self.skin_mask_full, loaded.w, loaded.h, pw, ph);
            let pdepth = downsample_f32(&self.depth_map, loaded.w, loaded.h, pw, ph);
            let sx = pw as f32 / loaded.w.max(1) as f32;
            let sy = ph as f32 / loaded.h.max(1) as f32;
            let pfaces: Vec<FaceDetection> = faces
                .iter()
                .map(|f| FaceDetection {
                    box_px: [
                        f.box_px[0] * sx,
                        f.box_px[1] * sy,
                        f.box_px[2] * sx,
                        f.box_px[3] * sy,
                    ],
                    landmarks: [
                        [f.landmarks[0][0] * sx, f.landmarks[0][1] * sy],
                        [f.landmarks[1][0] * sx, f.landmarks[1][1] * sy],
                        [f.landmarks[2][0] * sx, f.landmarks[2][1] * sy],
                        [f.landmarks[3][0] * sx, f.landmarks[3][1] * sy],
                        [f.landmarks[4][0] * sx, f.landmarks[4][1] * sy],
                    ],
                    score: f.score,
                })
                .collect();
            self.proxy = Some(DragProxy {
                w: pw,
                h: ph,
                rgb8: prgb,
                skin_full: pskin,
                depth: pdepth,
                faces: pfaces,
            });
            self.faces = faces;

            let exif_shooting = loaded.meta.shooting_summary();
            let exif_camera = loaded.meta.camera_summary();
            let exif_date = loaded.meta.date_time.clone();
            let cam = if !exif_camera.is_empty() {
                exif_camera.clone()
            } else if loaded.is_raw {
                "RAW 16-bit".into()
            } else {
                "RGB".into()
            };
            let ref_tag = self
                .ref_img
                .as_ref()
                .and_then(|r| r.path.file_name().and_then(|s| s.to_str()))
                .map(|n| format!(" · wzorzec: {n}"))
                .unwrap_or_default();
            let exif_tag = if exif_shooting.is_empty() {
                String::new()
            } else {
                format!(" · {exif_shooting}")
            };
            self.status = format!(
                "{} · {}×{} px · {}{exif_tag} · {}{}",
                p.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                loaded.w,
                loaded.h,
                cam,
                self.engine_short_label(),
                ref_tag
            );
            self.src = Some(LoadedPreview {
                path: p,
                w: loaded.w,
                h: loaded.h,
                rgb8: loaded.rgb8,
                is_raw: loaded.is_raw,
                camera_label: cam,
                exif_shooting,
                exif_camera,
                exif_date,
            });
            self.selected_mask_idx = if params.local_masks.is_empty() {
                None
            } else {
                Some(0)
            };
            self.active_preset = None;
            self.preset_base_params = None;
            self.preset_amount = 1.0;
            self.params = params.clone();
            self.cc_report = params.cc_measured.as_ref().map(|m| {
                calibrate_from_patches(m, None, [[0.0; 2]; 24], 4.0).report
            });
            self.history = vec![HistoryEntry {
                label: "Otwarcie zdjęcia".into(),
                params,
            }];
            self.history_pos = 0;
            self.tex_src = None;
            self.tex_src_orient_sig = 0;
            self.gpu_session = None;
            self.invalidate_render_caches();
            self.pending_obj_shapes.clear();
            self.pending_rect_start = None;
            self.pending_rect_cur = None;
            self.cc_corners.clear();
            self.zoom = 1.0;
            self.pan = egui::Vec2::ZERO;
            self.interactive_drag = false;
            self.settle_deadline = None;
            self.dirty = true;
        }
    }

    pub fn invalidate_render_caches(&mut self) {
        self.cached_skin_sig = 0;
        self.cached_skin.clear();
        self.cached_base_sig = 0;
        self.cached_base_rgb8.clear();
        self.cached_gain_sig = 0;
        self.cached_gain_rgb.clear();
        self.proxy_skin_sig = 0;
        self.proxy_skin.clear();
        self.proxy_base_sig = 0;
        self.proxy_base_rgb8.clear();
        self.proxy_gain_sig = 0;
        self.proxy_gain_rgb.clear();
    }

    /// Set the series-wide default reference (used by photos without an individual override).
    pub fn set_series_reference(&mut self, path: &Path) {
        if let Some((img, st)) = self.load_reference_cached(path) {
            self.ref_img = Some(img);
            self.ref_stats = Some(st);
            self.tex_ref = None;
            if let Some(ref mut ser) = self.series {
                ser.reference = Some(canonical_clean(path));
                ser.add_to_reference_bank(path);
                let _ = ser.save();
            }
            self.open_sections.insert("Wzorzec".into());
            self.dirty = true;
        }
    }

    /// Assign an individual reference strictly to the currently selected photo (stored in `*.retusz.json`).
    pub fn set_photo_reference(&mut self, path: &Path) {
        let clean = canonical_clean(path);
        if let Some((img, st)) = self.load_reference_cached(&clean) {
            self.ref_img = Some(img);
            self.ref_stats = Some(st);
            self.tex_ref = None;
            self.params.reference_path = Some(clean.to_string_lossy().into_owned());
            self.params.ref_colorchecker = false;
            if let Some(ref mut ser) = self.series {
                ser.add_to_reference_bank(&clean);
                let _ = ser.save();
            }
            self.record_history("Własny wzorzec zdjęcia");
            self.open_sections.insert("Wzorzec".into());
            self.dirty = true;
        }
    }

    /// Revert the current photo back to the series's default reference.
    pub fn use_series_reference_for_photo(&mut self) {
        self.params.reference_path = None;
        self.params.ref_colorchecker = false;
        if let Some(cur) = self.photos.get(self.idx).cloned() {
            let pr = self.params.clone();
            self.apply_effective_reference(&cur, &pr);
        }
        self.record_history("Wzorzec domyślny serii");
        self.dirty = true;
    }

    /// Disconnect the current photo from any reference (`__none__` standalone mode).
    pub fn set_photo_standalone(&mut self) {
        self.params.reference_path = Some("__none__".into());
        self.params.ref_colorchecker = false;
        self.ref_img = None;
        self.ref_stats = None;
        self.tex_ref = None;
        self.record_history("Brak wzorca (samodzielny edytor)");
        self.dirty = true;
    }

    pub fn add_to_reference_bank(&mut self, path: &Path) {
        if let Some(ref mut ser) = self.series {
            ser.add_to_reference_bank(path);
            let _ = ser.save();
            self.status = format!(
                "Dodano wzorzec do puli serii ({} wzorców)",
                ser.reference_bank.len()
            );
        }
    }

    /// Auto-pair every photo in the series with its closest OKLab perceptual match in `reference_bank`.
    pub fn auto_match_references_ai(&mut self) {
        let Some(ref mut ser) = self.series else { return };
        let cands: Vec<PathBuf> = ser
            .reference_bank
            .iter()
            .filter(|p| p.exists())
            .cloned()
            .collect();
        if cands.is_empty() {
            self.status = "Dodaj najpierw wzorce do puli serii.".into();
            return;
        }
        let prof = RawProfile::from_str_lossy(&self.settings.raw_profile);
        let mut ref_sigs: Vec<(PathBuf, [f32; 12])> = Vec::new();
        for r in cands {
            if let Ok(img) = load_preview_u8(&r, 160, prof) {
                ref_sigs.push((r, oklab_signature(&img.rgb8, img.w, img.h)));
            }
        }
        if ref_sigs.is_empty() {
            return;
        }
        let mut matched = 0usize;
        for ph in &self.photos {
            if let Ok(img) = load_preview_u8(ph, 160, prof) {
                let psig = oklab_signature(&img.rgb8, img.w, img.h);
                if let Some((best_r, _)) = ref_sigs.iter().min_by(|a, b| {
                    let da: f32 = a.1.iter().zip(psig.iter()).map(|(x, y)| (x - y).powi(2)).sum();
                    let db: f32 = b.1.iter().zip(psig.iter()).map(|(x, y)| (x - y).powi(2)).sum();
                    da.total_cmp(&db)
                }) {
                    let mut p = ser.params_for(ph);
                    p.reference_path = Some(best_r.to_string_lossy().into_owned());
                    p.ref_colorchecker = false;
                    let _ = ser.set_override(ph, &p);
                    matched += 1;
                }
            }
        }
        let _ = ser.save();
        if let Some(cur) = self.photos.get(self.idx).cloned() {
            let p = self.series.as_ref().unwrap().params_for(&cur);
            self.params = p.clone();
            self.apply_effective_reference(&cur, &p);
            self.dirty = true;
        }
        self.status = format!("AI dopasowało wzorce z puli dla {matched} zdjęć.");
    }

    /// 1-click section reset (`↺`) matching Python v0.9.3 accordion headers!
    pub fn reset_section(&mut self, section: &str) {
        let p = &mut self.params;
        match section {
            "Podstawowe" => {
                p.exposure = 0.0;
                p.contrast = 0.0;
                p.brightness = 0.0;
                p.dehaze = 0.0;
                p.highlights = 0.0;
                p.shadows = 0.0;
                p.whites = 0.0;
                p.blacks = 0.0;
                p.temp = 0.0;
                p.tint = 0.0;
                p.vibrance = 0.0;
                p.saturation = 0.0;
                p.clarity = 0.0;
                p.vignette = 0.0;
            }
            "Portret 3D" => {
                p.db = 0.0;
                p.plastic = 0.0;
                p.light_x = 0.0;
                p.light_y = 0.0;
                p.bg_exposure = 0.0;
                p.skin_fill = 0.0;
                p.skin_even = 0.0;
                p.mixed_light = 0.0;
                p.skin_cast = 0.0;
                p.skin_hue = 0.0;
                p.deshine = 0.0;
                p.blemish = 0.0;
                p.under_eye = 0.0;
                p.eyes_teeth = 0.0;
            }
            "Kolor HSL" => {
                p.hsl_hue = [0.0; 8];
                p.hsl_sat = [0.0; 8];
                p.hsl_lum = [0.0; 8];
                p.shadow_tone = 0.0;
                p.midtone_tone = 0.0;
                p.highlight_tone = 0.0;
                p.grading_balance = 0.0;
                p.hsl_green = 0.0;
                p.hsl_blue = 0.0;
                p.wide = 0.0;
                p.cube_lut_path = None;
                p.cube_lut_strength = 1.0;
            }
            "Krzywa tonalna" => {
                p.curve = ToneCurve::default();
            }
            "Optyka" => {
                p.lens_distortion = 0.0;
                p.lens_ca_red = 0.0;
                p.lens_ca_blue = 0.0;
                p.lens_defringe = 0.0;
                p.rotate_90 = 0;
                p.flip_h = false;
                p.flip_v = false;
            }
            "Detal" => {
                p.denoise = 0.0;
                p.texture = 0.0;
                p.sharpen_amount = 0.0;
                p.grain = 0.0;
            }
            "Wzorzec" => {
                p.strength = 0.0;
                p.skin = 1.0;
                p.cc_measured = None;
                self.cc_report = None;
            }
            _ => return,
        }
        self.record_history(format!("Zeruj sekcję: {section}"));
        self.dirty = true;
    }

    /// Apply a preset safely at `self.preset_amount` (0..150%) without erasing per-photo masks/crop/objects.
    pub fn apply_preset(&mut self, pr: Preset) {
        if self.preset_base_params.is_none() {
            self.preset_base_params = Some(self.params.clone());
        }
        let base = self.preset_base_params.clone().unwrap_or_else(|| self.params.clone());
        self.params = pr.apply_with_amount(&base, self.preset_amount);
        self.selected_preset = pr.name.clone();
        self.active_preset = Some(pr.clone());
        self.record_history(format!("Preset: {}", pr.name));
        self.status = format!(
            "Zastosowano preset „{}” ({:.0}%)",
            pr.name,
            self.preset_amount * 100.0
        );
        self.dirty = true;
    }

    /// Live-blend active preset strength (`0%..=150%`) with 150 FPS drag proxy.
    pub fn update_preset_amount(&mut self, amount: f32, dragging: bool) {
        self.preset_amount = amount.clamp(0.0, 1.5);
        if let Some(ref pr) = self.active_preset {
            let base = self.preset_base_params.clone().unwrap_or_else(|| self.params.clone());
            self.params = pr.apply_with_amount(&base, self.preset_amount);
            self.mark_slider_drag(dragging);
        }
    }

    pub fn delete_user_preset(&mut self, name: &str) {
        let dir = Self::presets_dir();
        if let Ok(rd) = fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("json") {
                    if let Ok(pr) = Preset::load_from_file(&p) {
                        if pr.name == name {
                            let _ = fs::remove_file(&p);
                        }
                    }
                }
            }
        }
        self.presets = Self::load_all_presets();
        self.status = format!("Usunięto własny preset „{name}”");
    }

    pub fn import_cube_lut(&mut self, path: &Path) {
        let clean = canonical_clean(path);
        match load_cube_lut_cached(&clean) {
            Ok(lut) => {
                self.params.cube_lut_path = Some(clean.to_string_lossy().into_owned());
                self.params.cube_lut_strength = 1.0;
                let lbl = lut
                    .title
                    .clone()
                    .or_else(|| clean.file_name().and_then(|s| s.to_str()).map(|s| s.to_string()))
                    .unwrap_or_else(|| "LUT .cube".into());
                self.open_sections.insert("Kolor HSL".into());
                self.record_history(format!("LUT 3D: {lbl}"));
                self.status = format!("Wczytano 3D LUT .cube ({}³): {lbl}", lut.lut.n);
                self.dirty = true;
            }
            Err(e) => {
                self.status = format!("Błąd wczytywania pliku .cube: {e}");
            }
        }
    }

    pub fn clear_cube_lut(&mut self) {
        self.params.cube_lut_path = None;
        self.params.cube_lut_strength = 1.0;
        self.record_history("Wyłącz 3D LUT .cube");
        self.dirty = true;
    }

    pub fn rotate_photo_90(&mut self, delta: i8) {
        let cur = self.params.rotate_90 as i8;
        self.params.rotate_90 = (cur + delta).rem_euclid(4) as u8;
        self.record_history(if delta > 0 {
            "Obrót 90° w prawo"
        } else {
            "Obrót 90° w lewo"
        });
        self.dirty = true;
    }

    pub fn toggle_flip_h(&mut self) {
        self.params.flip_h = !self.params.flip_h;
        self.record_history("Odbicie poziome");
        self.dirty = true;
    }

    pub fn toggle_flip_v(&mut self) {
        self.params.flip_v = !self.params.flip_v;
        self.record_history("Odbicie pionowe");
        self.dirty = true;
    }

    pub fn add_local_mask_linear(&mut self) {
        let idx = self.params.local_masks.len() + 1;
        self.params
            .local_masks
            .push(LocalMask::new_linear(format!("Gradient liniowy {idx}")));
        self.selected_mask_idx = Some(self.params.local_masks.len() - 1);
        self.active_tool = LocalTool::LocalMasks;
        self.record_history("Nowa maska: Gradient liniowy");
        self.dirty = true;
    }

    pub fn add_local_mask_radial(&mut self) {
        let idx = self.params.local_masks.len() + 1;
        self.params
            .local_masks
            .push(LocalMask::new_radial(format!("Maska radialna {idx}")));
        self.selected_mask_idx = Some(self.params.local_masks.len() - 1);
        self.active_tool = LocalTool::LocalMasks;
        self.record_history("Nowa maska: Radialna");
        self.dirty = true;
    }

    pub fn delete_local_mask(&mut self, idx: usize) {
        if idx < self.params.local_masks.len() {
            self.params.local_masks.remove(idx);
            self.selected_mask_idx = if self.params.local_masks.is_empty() {
                None
            } else {
                Some(idx.min(self.params.local_masks.len() - 1))
            };
            self.record_history("Usuń maskę lokalną");
            self.dirty = true;
        }
    }

    pub fn record_history(&mut self, label: impl Into<String>) {
        if self.history.get(self.history_pos).map(|e| &e.params) == Some(&self.params) {
            return;
        }
        self.history.truncate(self.history_pos + 1);
        self.history.push(HistoryEntry {
            label: label.into(),
            params: self.params.clone(),
        });
        if self.history.len() > 60 {
            self.history.remove(0);
        }
        self.history_pos = self.history.len() - 1;
        self.save_current_sidecar();
    }

    pub fn jump_history(&mut self, idx: usize) {
        if let Some(entry) = self.history.get(idx) {
            self.history_pos = idx;
            self.params = entry.params.clone();
            self.dirty = true;
            self.save_current_sidecar();
        }
    }

    pub fn undo(&mut self) {
        if self.history_pos > 0 {
            self.jump_history(self.history_pos - 1);
        }
    }

    pub fn redo(&mut self) {
        if self.history_pos + 1 < self.history.len() {
            self.jump_history(self.history_pos + 1);
        }
    }

    pub fn save_current_sidecar(&mut self) {
        if let Some(cur) = self.photos.get(self.idx).cloned() {
            if let Some(ref mut ser) = self.series {
                let _ = ser.set_override(&cur, &self.params);
            } else {
                let _ = retusz_core::params::save_sidecar(&cur, &self.params);
            }
        }
    }

    pub fn apply_clean_original(&mut self) {
        self.params = Params::clean_original(Some(&self.params));
        self.record_history("Czyste 0% (Oryginał)");
        self.dirty = true;
    }

    pub fn run_auto_tone(&mut self) {
        let Some(src) = &self.src else { return };
        let faces_n: Vec<FaceBox> = self
            .faces
            .iter()
            .map(|f| [
                f.box_px[0] / src.w.max(1) as f32,
                f.box_px[1] / src.h.max(1) as f32,
                f.box_px[2] / src.w.max(1) as f32,
                f.box_px[3] / src.h.max(1) as f32,
            ])
            .collect();
        let res = auto_tone_params(&src.rgb8, src.w, src.h, &faces_n);
        self.params.exposure = res.exposure;
        self.params.contrast = res.contrast;
        self.params.highlights = res.highlights;
        self.params.shadows = res.shadows;
        self.params.whites = res.whites;
        self.params.blacks = res.blacks;
        self.params.vibrance = res.vibrance;
        if let Some(sf) = res.skin_fill {
            self.params.skin_fill = sf;
        }
        if let Some(ml) = res.mixed_light {
            self.params.mixed_light = ml;
        }
        self.record_history("Auto Ton AI (ITA°)");
        self.dirty = true;
    }

    pub fn run_auto_wb(&mut self) {
        let Some(src) = &self.src else { return };
        let faces_n: Vec<FaceBox> = self
            .faces
            .iter()
            .map(|f| [
                f.box_px[0] / src.w.max(1) as f32,
                f.box_px[1] / src.h.max(1) as f32,
                f.box_px[2] / src.w.max(1) as f32,
                f.box_px[3] / src.h.max(1) as f32,
            ])
            .collect();
        let (dt, dti) = auto_wb_scene(&src.rgb8, src.w, src.h, &faces_n, 6.0, 0.78);
        self.params.temp = dt;
        self.params.tint = dti;
        self.record_history("Auto Balans Bieli");
        self.dirty = true;
    }

    pub fn sample_wb_eyedropper(&mut self, nx: f32, ny: f32) {
        let Some(src) = &self.src else { return };
        let cx = ((nx * src.w as f32).round() as usize).min(src.w.saturating_sub(1));
        let cy = ((ny * src.h as f32).round() as usize).min(src.h.saturating_sub(1));
        let mut patch = Vec::new();
        for dy in -2isize..=2 {
            let y = (cy as isize + dy).clamp(0, src.h as isize - 1) as usize;
            for dx in -2isize..=2 {
                let x = (cx as isize + dx).clamp(0, src.w as isize - 1) as usize;
                let i = (y * src.w + x) * 3;
                patch.push([src.rgb8[i], src.rgb8[i + 1], src.rgb8[i + 2]]);
            }
        }
        let (dt, dti) = solve_eyedropper(&patch);
        self.params.temp = dt;
        self.params.tint = dti;
        self.record_history("Pipeta WB (Bradford)");
        self.dirty = true;
    }

    pub fn commit_local_stroke(&mut self) {
        if self.active_stroke_pts.is_empty() {
            return;
        }
        let pts = std::mem::take(&mut self.active_stroke_pts);
        match self.active_tool {
            LocalTool::Heal => {
                self.params.heal_strokes.push(HealStroke {
                    size: self.brush_size * 0.65,
                    points: pts,
                });
                self.record_history("Pędzel Usuń (Q)");
                self.dirty = true;
            }
            LocalTool::Brush => {
                self.params.strokes.push(BrushStroke {
                    mode: if self.brush_mode_burn { "burn".into() } else { "dodge".into() },
                    size: self.brush_size,
                    strength: self.brush_strength,
                    softness: 0.55,
                    points: pts,
                });
                self.record_history(if self.brush_mode_burn {
                    "Pędzel Przyciemnij (K)"
                } else {
                    "Pędzel Rozjaśnij (K)"
                });
                self.dirty = true;
            }
            LocalTool::MaskAi => {
                self.params.mask_strokes.push(MaskStroke {
                    mode: if self.mask_mode_sub { "sub".into() } else { "add".into() },
                    size: self.brush_size,
                    softness: 0.40,
                    points: pts,
                });
                self.record_history(if self.mask_mode_sub {
                    "Maska AI: - Usuń"
                } else {
                    "Maska AI: + Dodaj"
                });
                self.dirty = true;
            }
            LocalTool::ObjectRemove => match self.obj_select_kind {
                ObjectSelectKind::Brush => {
                    self.pending_obj_shapes.push(ObjectShape::Brush {
                        size: self.obj_brush_size,
                        points: pts,
                    });
                }
                ObjectSelectKind::Lasso => {
                    if pts.len() >= 3 {
                        self.pending_obj_shapes.push(ObjectShape::Lasso { points: pts });
                    }
                }
                ObjectSelectKind::Rect => {}
            },
            _ => {}
        }
    }

    /// Execute Content-Aware AI Object Removal on all pending shapes (`Enter` or `✦ Usuń obiekt`).
    pub fn commit_object_removal(&mut self) {
        if self.pending_obj_shapes.is_empty() {
            return;
        }
        let shapes = std::mem::take(&mut self.pending_obj_shapes);
        self.pending_rect_start = None;
        self.pending_rect_cur = None;
        self.params.object_removals.push(ObjectRemovalOp {
            shapes,
            mode: self.obj_mode,
            dilate_px: self.obj_dilate_px,
            seed: self.obj_seed,
        });
        self.record_history("Usuwanie obiektu AI");
        self.status = format!(
            "Usunięto obiekt AI ({}) · operacji: {}",
            self.obj_mode.label_pl(),
            self.params.object_removals.len()
        );
        self.interactive_drag = false;
        self.dirty = true;
    }

    pub fn reroll_last_object_removal(&mut self) {
        if let Some(last) = self.params.object_removals.last_mut() {
            last.seed = (last.seed % 99) + 1;
            self.obj_seed = last.seed;
            let s = last.seed;
            self.record_history(format!("Obiekt AI: wariant #{s}"));
            self.status = format!("Wygenerowano nowy wariant tekstury AI (#{s})");
            self.interactive_drag = false;
            self.dirty = true;
        }
    }

    pub fn undo_last_object_removal(&mut self) {
        if self.params.object_removals.pop().is_some() {
            self.record_history("Cofnij usunięcie obiektu AI");
            self.interactive_drag = false;
            self.dirty = true;
        }
    }

    pub fn add_colorchecker_corner(&mut self, nx: f32, ny: f32) {
        self.cc_corners.push([nx.clamp(0.0, 1.0), ny.clamp(0.0, 1.0)]);
        if self.cc_corners.len() == 4 {
            let quad = [
                self.cc_corners[0],
                self.cc_corners[1],
                self.cc_corners[2],
                self.cc_corners[3],
            ];
            if let Some(ref src) = self.src {
                let cal = calibrate_from_quad(&src.rgb8, src.w, src.h, quad);
                self.params.cc_measured = Some(cal.measured_srgb);
                self.status = cal.report.summary_pl();
                self.cc_report = Some(cal.report);
                self.cc_corners.clear();
                self.active_tool = LocalTool::None;
                self.record_history("Kalibracja ColorChecker 24");
                self.dirty = true;
            }
        } else {
            self.status = format!(
                "ColorChecker 24: zaznacz narożnik {}/4 (LG → PG → PD → LD)",
                self.cc_corners.len() + 1
            );
        }
    }

    pub fn calibrate_colorchecker_from_file(&mut self, path: &Path) {
        if let Ok(loaded) = load_preview_u8(path, 1000, self.raw_profile()) {
            let cal = calibrate_from_quad(
                &loaded.rgb8,
                loaded.w,
                loaded.h,
                [[0.12, 0.14], [0.88, 0.14], [0.88, 0.86], [0.12, 0.86]],
            );
            self.params.cc_measured = Some(cal.measured_srgb);
            self.status = cal.report.summary_pl();
            self.cc_report = Some(cal.report);
            self.open_sections.insert("Wzorzec".into());
            self.record_history("Kalibracja ColorChecker 24 (plik)");
            self.dirty = true;
        }
    }

    pub fn clear_colorchecker(&mut self) {
        self.params.cc_measured = None;
        self.cc_report = None;
        self.cc_corners.clear();
        self.record_history("Wyłącz ColorChecker 24");
        self.dirty = true;
    }

    pub fn apply_aspect_crop(&mut self, aspect: &str) {
        let Some(ref src) = self.src else { return };
        self.params.aspect = aspect.to_string();
        if aspect == "orig" || aspect == "free" {
            self.params.crop = None;
            self.record_history("Reset kadru (Oryginał)");
            self.dirty = true;
            return;
        }
        let target_ar = match aspect {
            "4:5" => 4.0 / 5.0,
            "2:3" => 2.0 / 3.0,
            "1:1" => 1.0,
            "16:9" => 16.0 / 9.0,
            _ => return,
        };
        let cur_ar = src.w as f32 / src.h.max(1) as f32;
        let (cw, ch) = if cur_ar > target_ar {
            (target_ar / cur_ar, 1.0)
        } else {
            (1.0, cur_ar / target_ar)
        };
        let x0 = (1.0 - cw) * 0.5;
        let y0 = (1.0 - ch) * 0.5;
        self.params.crop = Some([x0, y0, x0 + cw, y0 + ch]);
        self.record_history(format!("Kadr {aspect}"));
        self.dirty = true;
    }

    /// 3-level cache signatures: `(skin_sig, base_sig, spatial_gain_sig)`.
    /// Dragging Exposure/Contrast/WB/HSL/Grading/Curve/LUT/Vignette hits ALL THREE caches (0.0 ms overhead!).
    fn compute_stage_signatures(&self) -> (u64, u64, u64) {
        let mut h_skin = DefaultHasher::new();
        self.idx.hash(&mut h_skin);
        self.params.rotate_90.hash(&mut h_skin);
        self.params.flip_h.hash(&mut h_skin);
        self.params.flip_v.hash(&mut h_skin);
        self.params.mask_strokes.len().hash(&mut h_skin);
        if let Ok(s) = serde_json::to_string(&self.params.mask_strokes) {
            s.hash(&mut h_skin);
        }
        let skin_sig = h_skin.finish();

        let mut h_base = DefaultHasher::new();
        skin_sig.hash(&mut h_base);
        self.params.lens_distortion.to_bits().hash(&mut h_base);
        self.params.lens_ca_red.to_bits().hash(&mut h_base);
        self.params.lens_ca_blue.to_bits().hash(&mut h_base);
        self.params.lens_defringe.to_bits().hash(&mut h_base);
        self.params.db.to_bits().hash(&mut h_base);
        self.params.blemish.to_bits().hash(&mut h_base);
        self.params.under_eye.to_bits().hash(&mut h_base);
        self.params.eyes_teeth.to_bits().hash(&mut h_base);
        if let Ok(s) = serde_json::to_string(&self.params.heal_strokes) {
            s.hash(&mut h_base);
        }
        if let Ok(s) = serde_json::to_string(&self.params.object_removals) {
            s.hash(&mut h_base);
        }
        let base_sig = h_base.finish();

        let mut h_gain = DefaultHasher::new();
        base_sig.hash(&mut h_gain);
        self.params.clarity.to_bits().hash(&mut h_gain);
        self.params.plastic.to_bits().hash(&mut h_gain);
        self.params.light_x.to_bits().hash(&mut h_gain);
        self.params.light_y.to_bits().hash(&mut h_gain);
        self.params.bg_exposure.to_bits().hash(&mut h_gain);
        self.params.deshine.to_bits().hash(&mut h_gain);
        self.params.mixed_light.to_bits().hash(&mut h_gain);
        self.params.skin_even.to_bits().hash(&mut h_gain);
        if let Some(la) = self.params.light_angle {
            la.to_bits().hash(&mut h_gain);
        }
        if let Ok(s) = serde_json::to_string(&self.params.strokes) {
            s.hash(&mut h_gain);
        }
        (skin_sig, base_sig, h_gain.finish())
    }

    /// Mark an interactive slider drag: renders immediately on 768px proxy + 17³ LUT (~3 ms)
    /// and schedules crisp full-res 33³ settle 80 ms after drag stops.
    pub fn mark_slider_drag(&mut self, dragging: bool) {
        self.dirty = true;
        if dragging {
            self.interactive_drag = true;
            self.settle_deadline = Some(Instant::now() + Duration::from_millis(85));
        } else {
            self.interactive_drag = false;
            self.settle_deadline = None;
        }
    }

    pub fn add_snapshot(&mut self, name: String) {
        let nm = if name.trim().is_empty() {
            format!("Migawka {}", self.snapshots.len() + 1)
        } else {
            name.trim().to_string()
        };
        self.snapshots.push(Snapshot::new(nm, &self.params));
    }

    pub fn apply_snapshot(&mut self, idx: usize) {
        if let Some(s) = self.snapshots.get(idx).cloned() {
            self.params = s.params;
            self.record_history(format!("Migawka: {}", s.name));
            self.dirty = true;
        }
    }

    pub fn delete_snapshot(&mut self, idx: usize) {
        if idx < self.snapshots.len() {
            self.snapshots.remove(idx);
        }
    }

    pub fn set_rating(&mut self, r: u8) {
        self.params.rating = r.min(5);
        self.save_current_sidecar();
    }

    pub fn set_flag(&mut self, f: i8) {
        self.params.flag = f.clamp(-1, 1);
        self.save_current_sidecar();
    }

    pub fn sync_series_from_current(&mut self) {
        if let Some(ref mut ser) = self.series {
            if ser.sync_from_params(&self.photos, &self.params).is_ok() {
                self.status = format!(
                    "Zsynchronizowano ustawienia dla serii ({} zdjęć)",
                    self.photos.len()
                );
            }
        }
    }

    pub fn section_active_count(&self, section: &str) -> usize {
        let p = &self.params;
        let nz = |v: f32| v.abs() > 1e-3;
        match section {
            "Podstawowe" => [
                p.exposure, p.contrast, p.brightness, p.dehaze, p.highlights, p.shadows, p.whites,
                p.blacks, p.temp, p.tint, p.vibrance, p.saturation, p.clarity, p.vignette,
            ]
            .into_iter()
            .filter(|&v| nz(v))
            .count(),
            "Krzywa tonalna" => {
                if p.curve.is_identity() { 0 } else { 1 }
            }
            "Portret 3D" => [
                p.db, p.plastic, p.skin_fill, p.skin_even, p.mixed_light, p.skin_cast, p.skin_hue,
                p.deshine, p.blemish, p.under_eye, p.eyes_teeth, p.bg_exposure, p.light_x,
                p.light_y,
            ]
            .into_iter()
            .filter(|&v| nz(v))
            .count(),
            "Kolor HSL" => {
                let mut c = [
                    p.shadow_tone,
                    p.midtone_tone,
                    p.highlight_tone,
                    p.grading_balance,
                    p.hsl_green,
                    p.hsl_blue,
                    p.wide,
                ]
                .into_iter()
                .filter(|&v| nz(v))
                .count();
                c += p.hsl_hue.iter().filter(|&&v| nz(v)).count();
                c += p.hsl_sat.iter().filter(|&&v| nz(v)).count();
                c += p.hsl_lum.iter().filter(|&&v| nz(v)).count();
                if p.cube_lut_path.is_some() && p.cube_lut_strength > 1e-3 {
                    c += 1;
                }
                c
            }
            "Optyka" => {
                let mut c = [p.lens_distortion, p.lens_ca_red, p.lens_ca_blue, p.lens_defringe]
                    .into_iter()
                    .filter(|&v| nz(v))
                    .count();
                if p.rotate_90 % 4 != 0 { c += 1; }
                if p.flip_h { c += 1; }
                if p.flip_v { c += 1; }
                c
            }
            "Detal" => [p.denoise, p.texture, p.sharpen_amount, p.grain]
                .into_iter()
                .filter(|&v| nz(v))
                .count(),
            "Wzorzec" => {
                let mut c = 0;
                if self.ref_img.is_some() && p.strength > 1e-3 {
                    c += 1;
                }
                if p.cc_measured.is_some() {
                    c += 1;
                }
                c
            }
            _ => 0,
        }
    }

    /// Ultra-fast Hybrid CPU+GPU interactive preview renderer:
    /// - During slider drag: 768px proxy + 17³ LUT + 3-level cache + Rayon CPU (no iGPU readback stall!) = ~3-6 ms!
    /// - After release (settle): full preview + 33³ LUT + Local Masks + Detail + Histogram/Vectorscope + in-place `tex.set(...)`.
    pub fn rerender(&mut self, ctx: &egui::Context) {
        let Some(src) = &self.src else { return };
        let t0 = Instant::now();

        let orient_sig: u64 = ((self.idx as u64) << 8)
            | ((self.params.rotate_90 as u64 & 3) << 2)
            | ((self.params.flip_h as u64) << 1)
            | (self.params.flip_v as u64);
        if self.tex_src.is_none() || self.tex_src_orient_sig != orient_sig {
            let (srgb, sw, sh) = if has_orientation_change(&self.params) {
                apply_orientation_rgb(
                    &src.rgb8,
                    src.w,
                    src.h,
                    self.params.rotate_90,
                    self.params.flip_h,
                    self.params.flip_v,
                )
            } else {
                (src.rgb8.clone(), src.w, src.h)
            };
            let cimg = egui::ColorImage::from_rgb([sw, sh], &srgb);
            if let Some(ref mut tex) = self.tex_src {
                tex.set(cimg, egui::TextureOptions::LINEAR);
            } else {
                self.tex_src = Some(ctx.load_texture("src_tex", cimg, egui::TextureOptions::LINEAR));
            }
            self.tex_src_orient_sig = orient_sig;
        }
        if let Some(rf) = &self.ref_img {
            if self.tex_ref.is_none() {
                let cimg = egui::ColorImage::from_rgb([rf.w, rf.h], &rf.rgb8);
                self.tex_ref = Some(ctx.load_texture("ref_tex", cimg, egui::TextureOptions::LINEAR));
            }
        }

        let (skin_sig, base_sig, gain_sig) = self.compute_stage_signatures();
        let fast_mode = self.interactive_drag && self.proxy.is_some();

        let (rw, rh, mut out) = if fast_mode {
            let proxy = self.proxy.as_ref().unwrap();
            let (raw_pw, raw_ph) = (proxy.w, proxy.h);
            let orient_chg = has_orientation_change(&self.params);
            let (pw, ph) = if orient_chg && (self.params.rotate_90 % 2 == 1) {
                (raw_ph, raw_pw)
            } else {
                (raw_pw, raw_ph)
            };
            let raw_boxes: Vec<FaceBox> = proxy.faces.iter().map(|f| f.box_px).collect();
            let raw_lms: Vec<Landmarks5> = proxy.faces.iter().map(|f| f.landmarks).collect();
            let boxes = if orient_chg {
                transform_faces(
                    &raw_boxes,
                    raw_pw,
                    raw_ph,
                    self.params.rotate_90,
                    self.params.flip_h,
                    self.params.flip_v,
                )
            } else {
                raw_boxes
            };
            let lms = if orient_chg {
                transform_landmarks(
                    &raw_lms,
                    raw_pw,
                    raw_ph,
                    self.params.rotate_90,
                    self.params.flip_h,
                    self.params.flip_v,
                )
            } else {
                raw_lms
            };
            let lms_opt = if lms.is_empty() { None } else { Some(lms.as_slice()) };

            if self.proxy_skin_sig != skin_sig || self.proxy_skin.len() != pw * ph {
                let sk_oriented = if orient_chg {
                    apply_orientation_scalar(
                        &proxy.skin_full,
                        raw_pw,
                        raw_ph,
                        self.params.rotate_90,
                        self.params.flip_h,
                        self.params.flip_v,
                    )
                    .0
                } else {
                    proxy.skin_full.clone()
                };
                self.proxy_skin = if !self.params.mask_strokes.is_empty() {
                    let ref_rgb = if orient_chg {
                        apply_orientation_rgb(
                            &proxy.rgb8,
                            raw_pw,
                            raw_ph,
                            self.params.rotate_90,
                            self.params.flip_h,
                            self.params.flip_v,
                        )
                        .0
                    } else {
                        proxy.rgb8.clone()
                    };
                    apply_mask_strokes(&sk_oriented, pw, ph, &self.params.mask_strokes, Some(&ref_rgb))
                } else {
                    sk_oriented
                };
                self.proxy_skin_sig = skin_sig;
            }
            if self.proxy_base_sig != base_sig
                || self.proxy_base_dims != (pw, ph)
                || self.proxy_base_rgb8.len() != pw * ph * 3
            {
                let mut oriented = if orient_chg {
                    apply_orientation_rgb(
                        &proxy.rgb8,
                        raw_pw,
                        raw_ph,
                        self.params.rotate_90,
                        self.params.flip_h,
                        self.params.flip_v,
                    )
                    .0
                } else {
                    proxy.rgb8.clone()
                };
                if has_lens_optics(&self.params) {
                    oriented = apply_lens_optics_u8(&oriented, pw, ph, &self.params);
                }
                let clean = if !self.params.object_removals.is_empty() {
                    apply_object_removals_u8(&oriented, pw, ph, &self.params.object_removals)
                } else {
                    oriented
                };
                let mut base = if self.params.db > 1e-3 && !boxes.is_empty() {
                    dodge_burn_v2(&clean, pw, ph, &self.proxy_skin, &boxes, self.params.db)
                } else {
                    clean
                };
                if !boxes.is_empty()
                    && (self.params.blemish > 1e-4 || self.params.under_eye > 1e-4 || self.params.eyes_teeth > 1e-4)
                {
                    base = apply_portrait_details_u8(
                        &base, pw, ph, &self.proxy_skin, &boxes, lms_opt,
                        self.params.blemish, self.params.eyes_teeth, self.params.under_eye,
                    );
                }
                if !self.params.heal_strokes.is_empty() {
                    base = apply_heal_strokes_u8(&base, pw, ph, &self.params.heal_strokes);
                }
                self.proxy_base_rgb8 = base;
                self.proxy_base_dims = (pw, ph);
                self.proxy_base_sig = base_sig;
            }
            let depth_oriented = if proxy.depth.len() == raw_pw * raw_ph {
                if orient_chg {
                    Some(
                        apply_orientation_scalar(
                            &proxy.depth,
                            raw_pw,
                            raw_ph,
                            self.params.rotate_90,
                            self.params.flip_h,
                            self.params.flip_v,
                        )
                        .0,
                    )
                } else {
                    None
                }
            } else {
                None
            };
            let depth_opt = if let Some(ref d) = depth_oriented {
                Some(d.as_slice())
            } else if !orient_chg && proxy.depth.len() == pw * ph {
                Some(proxy.depth.as_slice())
            } else {
                None
            };
            let has_sg = has_spatial_gain(&self.params, depth_opt.is_some());
            if self.proxy_gain_sig != gain_sig {
                self.proxy_gain_rgb = if has_sg {
                    compute_spatial_gain_rgb(
                        &self.proxy_base_rgb8, pw, ph, &self.proxy_skin, &self.params, &boxes, lms_opt, depth_opt,
                    )
                } else {
                    Vec::new()
                };
                self.proxy_gain_sig = gain_sig;
            }
            let (gw, gh) = if has_sg && self.proxy_gain_rgb.len() == pw * ph * 3 { (pw, ph) } else { (0, 0) };
            let src_stats = self.ref_stats.map(|_| ReferenceStats::from_rgb8(&self.proxy_base_rgb8));
            let (lut_bg, lut_sk) = build_studio_luts_grid(&self.params, src_stats, self.ref_stats, 17);
            let frame_opts = StudioFrameOpts {
                vignette: self.params.vignette,
                show_clip: self.show_clip,
                show_mask: self.show_mask_overlay,
            };
            // Always run Rayon CPU during drag: ZERO Intel iGPU readback stall -> 3-6 ms!
            let mut px = render_studio_dual_lut_cpu(
                &self.proxy_base_rgb8, pw, ph, &lut_bg, &lut_sk, &self.proxy_skin, pw, ph,
                &self.proxy_gain_rgb, gw, gh, frame_opts,
            );
            if has_active_local_masks(&self.params.local_masks) {
                px = apply_local_masks_u8(&px, pw, ph, &self.params.local_masks);
            }
            (pw, ph, px)
        } else {
            let (raw_sw, raw_sh) = (src.w, src.h);
            let orient_chg = has_orientation_change(&self.params);
            let (sw, sh) = if orient_chg && (self.params.rotate_90 % 2 == 1) {
                (raw_sh, raw_sw)
            } else {
                (raw_sw, raw_sh)
            };
            let raw_boxes: Vec<FaceBox> = self.faces.iter().map(|f| f.box_px).collect();
            let raw_lms: Vec<Landmarks5> = self.faces.iter().map(|f| f.landmarks).collect();
            let boxes = if orient_chg {
                transform_faces(
                    &raw_boxes,
                    raw_sw,
                    raw_sh,
                    self.params.rotate_90,
                    self.params.flip_h,
                    self.params.flip_v,
                )
            } else {
                raw_boxes
            };
            let lms = if orient_chg {
                transform_landmarks(
                    &raw_lms,
                    raw_sw,
                    raw_sh,
                    self.params.rotate_90,
                    self.params.flip_h,
                    self.params.flip_v,
                )
            } else {
                raw_lms
            };
            let lms_opt = if lms.is_empty() { None } else { Some(lms.as_slice()) };

            let mut skin_changed = false;
            let mut base_changed = false;
            let mut gain_changed = false;

            if self.cached_skin_sig != skin_sig || self.cached_skin.len() != sw * sh {
                let src_rgb = &self.src.as_ref().unwrap().rgb8;
                let sk_oriented = if orient_chg {
                    apply_orientation_scalar(
                        &self.skin_mask_full,
                        raw_sw,
                        raw_sh,
                        self.params.rotate_90,
                        self.params.flip_h,
                        self.params.flip_v,
                    )
                    .0
                } else {
                    self.skin_mask_full.clone()
                };
                self.cached_skin = if !self.params.mask_strokes.is_empty() {
                    let ref_rgb = if orient_chg {
                        apply_orientation_rgb(
                            src_rgb,
                            raw_sw,
                            raw_sh,
                            self.params.rotate_90,
                            self.params.flip_h,
                            self.params.flip_v,
                        )
                        .0
                    } else {
                        src_rgb.clone()
                    };
                    apply_mask_strokes(&sk_oriented, sw, sh, &self.params.mask_strokes, Some(&ref_rgb))
                } else {
                    sk_oriented
                };
                self.cached_skin_sig = skin_sig;
                skin_changed = true;
            }

            if self.cached_base_sig != base_sig
                || self.cached_base_dims != (sw, sh)
                || self.cached_base_rgb8.len() != sw * sh * 3
            {
                let src_rgb = &self.src.as_ref().unwrap().rgb8;
                let mut oriented = if orient_chg {
                    apply_orientation_rgb(
                        src_rgb,
                        raw_sw,
                        raw_sh,
                        self.params.rotate_90,
                        self.params.flip_h,
                        self.params.flip_v,
                    )
                    .0
                } else {
                    src_rgb.clone()
                };
                if has_lens_optics(&self.params) {
                    oriented = apply_lens_optics_u8(&oriented, sw, sh, &self.params);
                }
                let clean = if !self.params.object_removals.is_empty() {
                    apply_object_removals_u8(&oriented, sw, sh, &self.params.object_removals)
                } else {
                    oriented
                };
                let mut base = if self.params.db > 1e-3 && !boxes.is_empty() {
                    dodge_burn_v2(&clean, sw, sh, &self.cached_skin, &boxes, self.params.db)
                } else {
                    clean
                };
                if !boxes.is_empty()
                    && (self.params.blemish > 1e-4 || self.params.under_eye > 1e-4 || self.params.eyes_teeth > 1e-4)
                {
                    base = apply_portrait_details_u8(
                        &base, sw, sh, &self.cached_skin, &boxes, lms_opt,
                        self.params.blemish, self.params.eyes_teeth, self.params.under_eye,
                    );
                }
                if !self.params.heal_strokes.is_empty() {
                    base = apply_heal_strokes_u8(&base, sw, sh, &self.params.heal_strokes);
                }
                self.cached_base_rgb8 = base;
                self.cached_base_dims = (sw, sh);
                self.cached_base_sig = base_sig;
                base_changed = true;
            }

            let depth_oriented = if self.depth_map.len() == raw_sw * raw_sh && orient_chg {
                Some(
                    apply_orientation_scalar(
                        &self.depth_map,
                        raw_sw,
                        raw_sh,
                        self.params.rotate_90,
                        self.params.flip_h,
                        self.params.flip_v,
                    )
                    .0,
                )
            } else {
                None
            };
            let depth_opt = if let Some(ref d) = depth_oriented {
                Some(d.as_slice())
            } else if !orient_chg && self.depth_map.len() == sw * sh {
                Some(self.depth_map.as_slice())
            } else {
                None
            };
            let has_sg = has_spatial_gain(&self.params, depth_opt.is_some());
            if self.cached_gain_sig != gain_sig {
                self.cached_gain_rgb = if has_sg {
                    compute_spatial_gain_rgb(
                        &self.cached_base_rgb8, sw, sh, &self.cached_skin, &self.params, &boxes, lms_opt, depth_opt,
                    )
                } else {
                    Vec::new()
                };
                self.cached_gain_sig = gain_sig;
                gain_changed = true;
            }
            let (gw, gh) = if has_sg && self.cached_gain_rgb.len() == sw * sh * 3 { (sw, sh) } else { (0, 0) };

            let src_stats = self.ref_stats.map(|_| ReferenceStats::from_rgb8(&self.cached_base_rgb8));
            let (lut_bg, lut_sk) = build_studio_luts_grid(&self.params, src_stats, self.ref_stats, 33);

            let frame_opts = StudioFrameOpts {
                vignette: self.params.vignette,
                show_clip: self.show_clip,
                show_mask: self.show_mask_overlay,
            };

            let use_wgpu_compute = self.settings.device == "gpu" && self.gpu.is_some();
            let mut px = if use_wgpu_compute {
                let gpu = self.gpu.as_ref().unwrap();
                let can_reuse = self.gpu_session.as_ref().is_some_and(|s| {
                    s.w == sw && s.h == sh && s.mask_w == sw && s.mask_h == sh && s.gain_w == gw && s.gain_h == gh
                });
                if can_reuse {
                    let s = self.gpu_session.as_ref().unwrap();
                    if base_changed {
                        s.update_source_same_size(&self.cached_base_rgb8);
                    }
                    if skin_changed || gain_changed {
                        s.update_spatial_same_size(
                            if skin_changed { Some(&self.cached_skin) } else { None },
                            if gain_changed && has_sg { Some(&self.cached_gain_rgb) } else { None },
                        );
                    }
                    s.update_luts(&lut_bg, &lut_sk);
                    s.dispatch(frame_opts)
                } else {
                    let s = gpu.create_session(
                        &self.cached_base_rgb8, sw, sh, &lut_bg, &lut_sk, &self.cached_skin, sw, sh,
                        &self.cached_gain_rgb, gw, gh,
                    );
                    let out_gpu = s.dispatch(frame_opts);
                    self.gpu_session = Some(s);
                    out_gpu
                }
            } else {
                render_studio_dual_lut_cpu(
                    &self.cached_base_rgb8, sw, sh, &lut_bg, &lut_sk, &self.cached_skin, sw, sh,
                    &self.cached_gain_rgb, gw, gh, frame_opts,
                )
            };

            if has_active_local_masks(&self.params.local_masks) {
                px = apply_local_masks_u8(&px, sw, sh, &self.params.local_masks);
            }

            if self.params.denoise > 1e-4
                || self.params.texture.abs() > 1e-4
                || self.params.sharpen_amount > 1e-4
                || self.params.grain > 1e-4
            {
                px = retusz_core::detail::apply_detail_u8(
                    &px, sw, sh, Some(&self.cached_skin), self.params.sharpen_amount, &self.params.sharpen_mode,
                    self.params.texture, self.params.denoise, self.params.grain,
                );
            }

            // Full histogram & OKLCh 52° skin vectorscope on full-res settle
            self.histo = compute_histogram(&px);
            self.skin_vectorscope.clear();
            let step = ((sw * sh) / 500).max(1);
            let mut i = 0usize;
            while i < sw * sh {
                if self.cached_skin.get(i).copied().unwrap_or(0.0) > 0.35 || boxes.is_empty() {
                    let lin = retusz_core::color::srgb_to_lin([
                        px[i * 3] as f32 / 255.0,
                        px[i * 3 + 1] as f32 / 255.0,
                        px[i * 3 + 2] as f32 / 255.0,
                    ]);
                    let ok = retusz_core::tone::lin_to_oklab(lin);
                    self.skin_vectorscope.push((ok[1], ok[2]));
                }
                i += step;
            }
            (sw, sh, px)
        };

        if fast_mode {
            // Ultra-fast subsampled histogram during drag
            self.histo = compute_histogram(&out);
        }

        // Optional translucent crimson rubylith preview for active Local Adjustment Mask (`Maski L`)
        if self.active_tool == LocalTool::LocalMasks && self.show_local_mask_overlay {
            if let Some(mask) = self
                .selected_mask_idx
                .and_then(|i| self.params.local_masks.get(i))
            {
                apply_mask_rubylith_u8(&mut out, rw, rh, mask);
            }
        }

        self.res_rgb8 = out;
        self.res_w = rw;
        self.res_h = rh;
        let cimg = egui::ColorImage::from_rgb([rw, rh], &self.res_rgb8);
        if let Some(ref mut tex) = self.tex_res {
            tex.set(cimg, egui::TextureOptions::LINEAR);
        } else {
            self.tex_res = Some(ctx.load_texture("res_tex", cimg, egui::TextureOptions::LINEAR));
        }
        self.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.dirty = false;
    }

    /// True 16-bit full-resolution export of a single photo or the entire series (parallel Rayon).
    pub fn execute_export(&mut self) {
        let targets: Vec<PathBuf> = if self.export_all_series && !self.photos.is_empty() {
            self.photos.clone()
        } else if let Some(cur) = self.photos.get(self.idx) {
            vec![cur.clone()]
        } else {
            return;
        };
        let parent = targets[0].parent().unwrap_or_else(|| Path::new("."));
        let out_dir = parent.join(&self.settings.output_subfolder);
        let raw_prof = self.raw_profile();
        let dst_cs = ColorSpace::from_name(&self.export_opts.color_space);
        let opts = self.export_opts.clone();
        let cur_params = self.params.clone();
        let series_clone = self.series.clone();
        let cur_ref_stats = self.ref_stats;

        if targets.len() == 1 {
            let src_p = &targets[0];
            let stem = src_p.file_stem().and_then(|s| s.to_str()).unwrap_or("wynik");
            let dest = out_dir.join(format!("{}{}.{}", stem, opts.suffix, opts.format.extension()));
            match load_photo_u16(src_p, raw_prof) {
                Ok(loaded) => {
                    let proxy8: Vec<u8> = loaded.rgb16.iter().map(|&v| (v >> 8) as u8).collect();
                    let dets = detect_faces_fallback(&proxy8, loaded.w, loaded.h);
                    let boxes: Vec<FaceBox> = dets.iter().map(|f| f.box_px).collect();
                    let lms: Vec<Landmarks5> = dets.iter().map(|f| f.landmarks).collect();
                    let (mut out16, ow, oh) = render_photo_u16(
                        &loaded.rgb16,
                        loaded.w,
                        loaded.h,
                        &cur_params,
                        &boxes,
                        if lms.is_empty() { None } else { Some(lms.as_slice()) },
                        None,
                        cur_ref_stats,
                    );
                    if dst_cs != ColorSpace::Srgb {
                        out16 = convert_u16(&out16, ColorSpace::Srgb, dst_cs);
                    }
                    match export_photo(&out16, ow, oh, &dest, &opts) {
                        Ok(()) => self.status = format!("Zapisano eksport: {}", dest.display()),
                        Err(e) => self.status = format!("Błąd eksportu: {e}"),
                    }
                }
                Err(e) => self.status = format!("Błąd wczytywania oryginału: {e}"),
            }
        } else {
            // Resolve per-photo effective reference stats for accurate batch export!
            let results = export_batch_parallel(&targets, &out_dir, &opts, |ph| {
                let loaded = load_photo_u16(ph, raw_prof)?;
                let p = series_clone
                    .as_ref()
                    .map(|s| s.params_for(ph))
                    .unwrap_or_else(|| cur_params.clone());
                let r_stats = series_clone
                    .as_ref()
                    .and_then(|s| s.effective_reference_for(ph, Some(&p)).0)
                    .and_then(|rp| load_preview_u8(&rp, 800, raw_prof).ok())
                    .map(|img| ReferenceStats::from_rgb8(&img.rgb8))
                    .or(cur_ref_stats);
                let proxy8: Vec<u8> = loaded.rgb16.iter().map(|&v| (v >> 8) as u8).collect();
                let dets = detect_faces_fallback(&proxy8, loaded.w, loaded.h);
                let boxes: Vec<FaceBox> = dets.iter().map(|f| f.box_px).collect();
                let lms: Vec<Landmarks5> = dets.iter().map(|f| f.landmarks).collect();
                let (mut out16, ow, oh) = render_photo_u16(
                    &loaded.rgb16,
                    loaded.w,
                    loaded.h,
                    &p,
                    &boxes,
                    if lms.is_empty() { None } else { Some(lms.as_slice()) },
                    None,
                    r_stats,
                );
                if dst_cs != ColorSpace::Srgb {
                    out16 = convert_u16(&out16, ColorSpace::Srgb, dst_cs);
                }
                Ok((out16, ow, oh))
            });
            let ok_cnt = results.iter().filter(|(_, r)| r.is_ok()).count();
            self.status = format!(
                "Wyeksportowano {ok_cnt}/{} zdjęć do {}",
                targets.len(),
                out_dir.display()
            );
        }
        self.settings.export = self.export_opts.clone();
        let _ = self.settings.save();
    }

    pub fn build_ai_transfer(&mut self, ctx: &egui::Context) {
        let (Some(op), Some(ap)) = (self.ai_orig_path.clone(), self.ai_grade_path.clone()) else {
            return;
        };
        let Ok(orig) = load_preview_u8(&op, 1000, self.raw_profile()) else { return };
        let Ok(ai_img) = load_preview_u8(&ap, 1000, self.raw_profile()) else { return };
        let (w, h) = (orig.w, orig.h);
        let orig_f: Vec<f32> = orig.rgb8.iter().map(|&v| v as f32 / 255.0).collect();

        let mut ai_f = vec![0.0f32; w * h * 3];
        for y in 0..h {
            let sy = (y * ai_img.h) / h.max(1);
            for x in 0..w {
                let sx = (x * ai_img.w) / w.max(1);
                let si = (sy * ai_img.w + sx) * 3;
                let di = (y * w + x) * 3;
                ai_f[di] = ai_img.rgb8[si] as f32 / 255.0;
                ai_f[di + 1] = ai_img.rgb8[si + 1] as f32 / 255.0;
                ai_f[di + 2] = ai_img.rgb8[si + 2] as f32 / 255.0;
            }
        }
        let grid = fit_bgu(&orig_f, &ai_f, None, w, h, 8.0, 8, 1e-4);
        let cache = PreviewCache::build(orig_f, w, h, &grid, &grid, 1.0, 1.0);
        let out8 = cache.mix_rgb8(self.ai_params, None);
        self.ai_res_dims = (w, h);
        self.ai_res_rgb8 = out8;
        let cimg = egui::ColorImage::from_rgb([w, h], &self.ai_res_rgb8);
        self.tex_ai_res = Some(ctx.load_texture("ai_res_tex", cimg, egui::TextureOptions::LINEAR));
        self.ai_cache = Some(cache);
        self.status = "Transfer gradingu AI (BGU) gotowy".into();
    }

    pub fn update_ai_transfer_mix(&mut self, ctx: &egui::Context) {
        if let Some(ref cache) = self.ai_cache {
            let (w, h) = self.ai_res_dims;
            self.ai_res_rgb8 = cache.mix_rgb8(self.ai_params, None);
            let cimg = egui::ColorImage::from_rgb([w, h], &self.ai_res_rgb8);
            if let Some(ref mut tex) = self.tex_ai_res {
                tex.set(cimg, egui::TextureOptions::LINEAR);
            } else {
                self.tex_ai_res = Some(ctx.load_texture("ai_res_tex", cimg, egui::TextureOptions::LINEAR));
            }
        }
    }
}
