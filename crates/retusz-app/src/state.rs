//! Core Studio application state, GPU/CPU render orchestration, named clickable History,
//! Snapshots A/B, Series & Settings persistence, and Smart Library filters (`retusz-app`).
//! Author: Jack4B.

use eframe::egui;
use retusz_ai::depth::depth_luma_fallback;
use retusz_ai::faces::{detect_faces_fallback, FaceDetection};
use retusz_core::bgu::{fit_bgu, PreviewCache};
use retusz_core::dnb::{apply_mask_strokes, dodge_burn_v2, skin_mask, FaceBox};
use retusz_core::export::{export_batch_parallel, export_photo, ExportOptions};
use retusz_core::histo::{compute_histogram, Histogram};
use retusz_core::params::{
    builtin_presets, BrushStroke, HealStroke, MaskStroke, Params, Preset, Snapshot, TransferParams,
};
use retusz_core::pipeline::{
    build_studio_luts, compute_spatial_gain_rgb, render_photo_u16, ReferenceStats,
};
use retusz_core::settings::Settings;
use retusz_core::sidecar::{list_images_in_dir, Series};
use retusz_core::skin_physics::{
    apply_heal_strokes_u8, apply_portrait_details_u8, Landmarks5,
};
use retusz_core::tone::auto_tone_params;
use retusz_core::wb::{auto_wb_scene, solve_eyedropper};
use retusz_gpu::{render_studio_dual_lut_cpu, GpuPhotoSession, GpuRenderer, StudioFrameOpts};
use retusz_io::icc::{convert_u16, ColorSpace};
use retusz_io::loader::{load_photo_u16, load_preview_u8};
use retusz_io::raw::RawProfile;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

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
    Crop,    // Kadr (C)
    Heal,    // Usuń (Q)
    Brush,   // Pędzel (K)
    WbDrop,  // Pipeta (W)
    MaskAi,  // Maska AI (M)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmartCollection {
    All,
    Picked,
    Unflagged,
    Rejected,
    Rated3Plus,
    Edited,
}

#[derive(Debug, Clone)]
pub struct HistoryEntry {
    pub label: String,
    pub params: Params,
}

#[derive(Debug, Clone)]
pub struct LoadedPreview {
    pub path: PathBuf,
    pub w: usize,
    pub h: usize,
    pub rgb8: Vec<u8>,
    pub is_raw: bool,
    pub camera_label: String,
}

pub struct RetuszStudioApp {
    // Workspace & Navigation
    pub mode: AppMode,
    pub focus_mode: bool,
    pub show_filmstrip: bool,
    pub fullscreen: bool,
    pub settings: Settings,
    pub series: Option<Series>,
    pub workspace_folders: Vec<(PathBuf, usize)>,
    pub photos: Vec<PathBuf>,
    pub idx: usize,
    pub compare_idx: Option<usize>,

    // Library filtering & thumbnails
    pub smart_filter: SmartCollection,
    pub lib_search: String,
    pub lib_cols: usize,
    pub thumb_cache: HashMap<PathBuf, egui::TextureHandle>,

    // Active Photo & Cached Analysis
    pub src: Option<LoadedPreview>,
    pub faces: Vec<FaceDetection>,
    pub skin_mask_full: Vec<f32>,
    pub depth_map: Vec<f32>,
    pub res_rgb8: Vec<u8>,
    pub res_w: usize,
    pub res_h: usize,
    pub skin_vectorscope: Vec<(f32, f32)>, // (a, b) OKLab samples on skin

    // Reference matching
    pub ref_img: Option<LoadedPreview>,
    pub ref_stats: Option<ReferenceStats>,

    // Params, Named History, Snapshots A/B, Presets
    pub params: Params,
    pub history: Vec<HistoryEntry>,
    pub history_pos: usize,
    pub snapshots: Vec<Snapshot>,
    pub new_snapshot_name: String,
    pub clipboard: Option<Params>,
    pub presets: Vec<Preset>,
    pub selected_preset: String,
    pub new_preset_name: String,
    pub show_save_preset: bool,

    // Collapsible 5-section Accordion state
    pub open_sections: HashSet<String>,
    pub hsl_tab: usize, // 0 = Barwa, 1 = Nasycenie, 2 = Jasność

    // Local Tools Drawer (C / Q / K / W / M)
    pub active_tool: LocalTool,
    pub brush_mode_burn: bool,
    pub brush_size: f32,
    pub brush_strength: f32,
    pub mask_mode_sub: bool,
    pub show_mask_overlay: bool,
    pub active_stroke_pts: Vec<[f32; 2]>,

    // Canvas Viewport
    pub canvas_view: CanvasView,
    pub split_pos: f32,
    pub zoom: f32,
    pub pan: egui::Vec2,
    pub show_clip: bool,
    pub hold_original: bool,
    pub histo: Histogram,

    // Textures
    pub tex_src: Option<egui::TextureHandle>,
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
    pub export_opts: ExportOptions,
    pub export_all_series: bool,

    // Engine & Telemetry
    pub gpu: Option<GpuRenderer>,
    pub gpu_session: Option<GpuPhotoSession>,
    pub gpu_label: String,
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
            .map(|g| format!("GPU wgpu: {}", g.adapter_name))
            .unwrap_or_else(|| "CPU (Rayon SIMD)".to_string());
        let presets = Self::load_all_presets();
        let open_sections: HashSet<String> = settings.open_panels.iter().cloned().collect();
        let export_opts = settings.export.clone();
        let fullscreen = settings.window_mode == "fullscreen";

        let mut app = Self {
            mode: if initial_path.as_deref().is_some_and(|p| p.is_file()) { AppMode::Edycja } else { AppMode::Biblioteka },
            focus_mode: false,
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
            src: None,
            faces: Vec::new(),
            skin_mask_full: Vec::new(),
            depth_map: Vec::new(),
            res_rgb8: Vec::new(),
            res_w: 0,
            res_h: 0,
            skin_vectorscope: Vec::new(),
            ref_img: None,
            ref_stats: None,
            params: Params::default(),
            history: vec![HistoryEntry { label: "Otwarcie zdjęcia".into(), params: Params::default() }],
            history_pos: 0,
            snapshots: Vec::new(),
            new_snapshot_name: String::new(),
            clipboard: None,
            presets,
            selected_preset: "Portret naturalny".into(),
            new_preset_name: String::new(),
            show_save_preset: false,
            open_sections,
            hsl_tab: 1,
            active_tool: LocalTool::None,
            brush_mode_burn: false,
            brush_size: 0.035,
            brush_strength: 0.55,
            mask_mode_sub: false,
            show_mask_overlay: false,
            active_stroke_pts: Vec::new(),
            canvas_view: CanvasView::Wynik,
            split_pos: 0.5,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            show_clip: false,
            hold_original: false,
            histo: Histogram::default(),
            tex_src: None,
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
            export_opts,
            export_all_series: false,
            gpu,
            gpu_session: None,
            gpu_label,
            last_render_ms: 0.0,
            dirty: false,
            status: "Retusz 1.0 (Native Rust) · Gotowy".into(),
            screenshot_out: None,
            screenshot_frames: 0,
        };

        // Immediately discover workspace folders from last_folder or home/Pictures so Biblioteka (G) is populated on launch!
        app.refresh_initial_folders();

        if let Some(rp) = reference {
            app.set_reference(&rp);
        }
        if let Some(p) = initial_path {
            app.open_path(&p);
        }
        app
    }

    pub fn refresh_initial_folders(&mut self) {
        let seed_dir = if !self.settings.last_folder.is_empty() && Path::new(&self.settings.last_folder).is_dir() {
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
            self.workspace_folders = Series::discover_workspace_folders(&dir, &self.settings.output_subfolder);
        }
    }

    pub fn raw_profile(&self) -> RawProfile {
        RawProfile::from_str_lossy(&self.settings.raw_profile)
    }

    pub fn presets_dir() -> PathBuf {
        let base = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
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

    pub fn open_path(&mut self, path: &Path) {
        let folder = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
        };
        self.settings.add_recent_folder(&folder);
        let _ = self.settings.save();
        self.workspace_folders = Series::discover_workspace_folders(&folder, &self.settings.output_subfolder);

        let ser = Series::load(&folder);
        if let Some(ref r) = ser.reference.clone() {
            if r.exists() && self.ref_img.is_none() {
                self.set_reference(r);
            }
        }
        self.series = Some(ser);
        self.thumb_cache.clear();

        let files = list_images_in_dir(&folder);
        if path.is_dir() {
            self.photos = files;
            if !self.photos.is_empty() {
                self.select_photo(0);
            }
        } else if path.is_file() {
            if files.contains(&path.to_path_buf()) {
                let pos = files.iter().position(|p| p == path).unwrap_or(0);
                self.photos = files;
                self.select_photo(pos);
            } else {
                self.photos = vec![path.to_path_buf()];
                self.select_photo(0);
            }
            self.mode = AppMode::Edycja;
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
            self.faces = faces;

            let cam = match (&loaded.meta.make, &loaded.meta.model) {
                (Some(mk), Some(md)) => format!("{mk} {md}"),
                (None, Some(md)) => md.clone(),
                _ => if loaded.is_raw { "RAW 16-bit".into() } else { "RGB".into() },
            };
            self.status = format!(
                "{} · {}×{} px · {} · {}",
                p.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                loaded.w,
                loaded.h,
                cam,
                self.gpu_label
            );
            self.src = Some(LoadedPreview {
                path: p,
                w: loaded.w,
                h: loaded.h,
                rgb8: loaded.rgb8,
                is_raw: loaded.is_raw,
                camera_label: cam,
            });
            self.params = params.clone();
            self.history = vec![HistoryEntry { label: "Otwarcie zdjęcia".into(), params }];
            self.history_pos = 0;
            self.tex_src = None;
            self.gpu_session = None;
            self.zoom = 1.0;
            self.pan = egui::Vec2::ZERO;
            self.dirty = true;
        }
    }

    pub fn set_reference(&mut self, path: &Path) {
        if let Ok(loaded) = load_preview_u8(path, 800, self.raw_profile()) {
            self.ref_stats = Some(ReferenceStats::from_rgb8(&loaded.rgb8));
            self.ref_img = Some(LoadedPreview {
                path: path.to_path_buf(),
                w: loaded.w,
                h: loaded.h,
                rgb8: loaded.rgb8,
                is_raw: loaded.is_raw,
                camera_label: "Wzorzec".into(),
            });
            self.tex_ref = None;
            if let Some(ref mut ser) = self.series {
                ser.reference = Some(path.to_path_buf());
                ser.add_to_reference_bank(path);
                let _ = ser.save();
            }
            self.open_sections.insert("Wzorzec".into());
            self.dirty = true;
        }
    }

    pub fn clear_reference(&mut self) {
        self.ref_img = None;
        self.ref_stats = None;
        self.tex_ref = None;
        if let Some(ref mut ser) = self.series {
            ser.reference = None;
            let _ = ser.save();
        }
        self.dirty = true;
    }

    /// Record a named checkpoint in clickable `Historia zmian`.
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
                self.params.heal_strokes.push(HealStroke { size: self.brush_size * 0.65, points: pts });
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
                self.record_history(if self.brush_mode_burn { "Pędzel Przyciemnij (K)" } else { "Pędzel Rozjaśnij (K)" });
                self.dirty = true;
            }
            LocalTool::MaskAi => {
                self.params.mask_strokes.push(MaskStroke {
                    mode: if self.mask_mode_sub { "sub".into() } else { "add".into() },
                    size: self.brush_size,
                    softness: 0.40,
                    points: pts,
                });
                self.record_history(if self.mask_mode_sub { "Maska AI: - Usuń" } else { "Maska AI: + Dodaj" });
                self.dirty = true;
            }
            _ => {}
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
                self.status = format!("Zsynchronizowano ustawienia dla serii ({} zdjęć)", self.photos.len());
            }
        }
    }

    /// Count active non-default adjustments per accordion section (`• N`).
    pub fn section_active_count(&self, section: &str) -> usize {
        let p = &self.params;
        let nz = |v: f32| v.abs() > 1e-3;
        match section {
            "Podstawowe" => {
                [p.exposure, p.contrast, p.brightness, p.dehaze, p.highlights, p.shadows, p.whites, p.blacks, p.temp, p.tint, p.vibrance, p.saturation, p.clarity, p.vignette]
                    .into_iter()
                    .filter(|&v| nz(v))
                    .count()
            }
            "Portret 3D" => {
                [p.db, p.plastic, p.skin_fill, p.skin_even, p.mixed_light, p.skin_cast, p.skin_hue, p.deshine, p.blemish, p.under_eye, p.eyes_teeth, p.bg_exposure, p.light_x, p.light_y]
                    .into_iter()
                    .filter(|&v| nz(v))
                    .count()
            }
            "Kolor HSL" => {
                let mut c = [p.shadow_tone, p.midtone_tone, p.highlight_tone, p.grading_balance, p.hsl_green, p.hsl_blue, p.wide]
                    .into_iter()
                    .filter(|&v| nz(v))
                    .count();
                c += p.hsl_hue.iter().filter(|&&v| nz(v)).count();
                c += p.hsl_sat.iter().filter(|&&v| nz(v)).count();
                c += p.hsl_lum.iter().filter(|&&v| nz(v)).count();
                c
            }
            "Detal" => {
                [p.denoise, p.texture, p.sharpen_amount, p.grain]
                    .into_iter()
                    .filter(|&v| nz(v))
                    .count()
            }
            "Wzorzec" => {
                if self.ref_img.is_some() && p.strength > 1e-3 { 1 } else { 0 }
            }
            _ => 0,
        }
    }

    /// Render the interactive preview using dual 33^3 LUTs + GPU (`wgpu`) / parallel Rayon fallback.
    pub fn rerender(&mut self, ctx: &egui::Context) {
        let Some(src) = &self.src else { return };
        let t0 = Instant::now();

        if self.tex_src.is_none() {
            let cimg = egui::ColorImage::from_rgb([src.w, src.h], &src.rgb8);
            self.tex_src = Some(ctx.load_texture("src_tex", cimg, egui::TextureOptions::LINEAR));
        }
        if let Some(rf) = &self.ref_img {
            if self.tex_ref.is_none() {
                let cimg = egui::ColorImage::from_rgb([rf.w, rf.h], &rf.rgb8);
                self.tex_ref = Some(ctx.load_texture("ref_tex", cimg, egui::TextureOptions::LINEAR));
            }
        }

        let boxes: Vec<FaceBox> = self.faces.iter().map(|f| f.box_px).collect();
        let lms: Vec<Landmarks5> = self.faces.iter().map(|f| f.landmarks).collect();
        let lms_opt = if lms.is_empty() { None } else { Some(lms.as_slice()) };

        let skin = if !self.params.mask_strokes.is_empty() {
            apply_mask_strokes(&self.skin_mask_full, src.w, src.h, &self.params.mask_strokes, Some(&src.rgb8))
        } else {
            self.skin_mask_full.clone()
        };

        let mut base = if self.params.db > 1e-3 && !boxes.is_empty() {
            dodge_burn_v2(&src.rgb8, src.w, src.h, &skin, &boxes, self.params.db)
        } else {
            src.rgb8.clone()
        };
        if !boxes.is_empty() && (self.params.blemish > 1e-4 || self.params.under_eye > 1e-4 || self.params.eyes_teeth > 1e-4) {
            base = apply_portrait_details_u8(
                &base, src.w, src.h, &skin, &boxes, lms_opt,
                self.params.blemish, self.params.eyes_teeth, self.params.under_eye,
            );
        }
        if !self.params.heal_strokes.is_empty() {
            base = apply_heal_strokes_u8(&base, src.w, src.h, &self.params.heal_strokes);
        }

        let depth_opt = if self.depth_map.len() == src.w * src.h {
            Some(self.depth_map.as_slice())
        } else {
            None
        };
        let gain_rgb = compute_spatial_gain_rgb(&base, src.w, src.h, &skin, &self.params, &boxes, lms_opt, depth_opt);
        let src_stats = self.ref_stats.map(|_| ReferenceStats::from_rgb8(&base));
        let (lut_bg, lut_sk) = build_studio_luts(&self.params, src_stats, self.ref_stats);

        let frame_opts = StudioFrameOpts {
            vignette: self.params.vignette,
            show_clip: self.show_clip,
            show_mask: self.show_mask_overlay,
        };
        let mut out = if let Some(ref gpu) = self.gpu {
            let can_reuse = self.gpu_session.as_ref().is_some_and(|s| {
                s.w == src.w
                    && s.h == src.h
                    && s.mask_w == src.w
                    && s.mask_h == src.h
                    && s.gain_w == src.w
                    && s.gain_h == src.h
            });
            if can_reuse {
                let s = self.gpu_session.as_ref().unwrap();
                s.update_source_same_size(&base);
                s.update_spatial_same_size(Some(&skin), Some(&gain_rgb));
                s.update_luts(&lut_bg, &lut_sk);
                s.dispatch(frame_opts)
            } else {
                let s = gpu.create_session(
                    &base, src.w, src.h, &lut_bg, &lut_sk, &skin, src.w, src.h, &gain_rgb, src.w, src.h,
                );
                let px = s.dispatch(frame_opts);
                self.gpu_session = Some(s);
                px
            }
        } else {
            render_studio_dual_lut_cpu(
                &base, src.w, src.h, &lut_bg, &lut_sk, &skin, src.w, src.h, &gain_rgb, src.w, src.h, frame_opts,
            )
        };

        if self.params.denoise > 1e-4 || self.params.texture.abs() > 1e-4 || self.params.sharpen_amount > 1e-4 || self.params.grain > 1e-4 {
            out = retusz_core::detail::apply_detail_u8(
                &out, src.w, src.h, Some(&skin), self.params.sharpen_amount, &self.params.sharpen_mode,
                self.params.texture, self.params.denoise, self.params.grain,
            );
        }

        self.histo = compute_histogram(&out);
        // Sample OKLab (a, b) skin points for the live OKLCh 52° skin vectorscope
        self.skin_vectorscope.clear();
        let step = ((src.w * src.h) / 600).max(1);
        let mut i = 0usize;
        while i < src.w * src.h {
            if skin.get(i).copied().unwrap_or(0.0) > 0.35 || boxes.is_empty() {
                let lin = retusz_core::color::srgb_to_lin([
                    out[i * 3] as f32 / 255.0,
                    out[i * 3 + 1] as f32 / 255.0,
                    out[i * 3 + 2] as f32 / 255.0,
                ]);
                let ok = retusz_core::tone::lin_to_oklab(lin);
                self.skin_vectorscope.push((ok[1], ok[2]));
            }
            i += step;
        }

        self.res_rgb8 = out;
        self.res_w = src.w;
        self.res_h = src.h;
        let cimg = egui::ColorImage::from_rgb([src.w, src.h], &self.res_rgb8);
        self.tex_res = Some(ctx.load_texture("res_tex", cimg, egui::TextureOptions::LINEAR));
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
        let ref_stats = self.ref_stats;
        let cur_params = self.params.clone();
        let series_clone = self.series.clone();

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
                        &loaded.rgb16, loaded.w, loaded.h, &cur_params, &boxes,
                        if lms.is_empty() { None } else { Some(lms.as_slice()) }, None, ref_stats,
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
            let results = export_batch_parallel(&targets, &out_dir, &opts, |ph| {
                let loaded = load_photo_u16(ph, raw_prof)?;
                let p = series_clone.as_ref().map(|s| s.params_for(ph)).unwrap_or_else(|| cur_params.clone());
                let proxy8: Vec<u8> = loaded.rgb16.iter().map(|&v| (v >> 8) as u8).collect();
                let dets = detect_faces_fallback(&proxy8, loaded.w, loaded.h);
                let boxes: Vec<FaceBox> = dets.iter().map(|f| f.box_px).collect();
                let lms: Vec<Landmarks5> = dets.iter().map(|f| f.landmarks).collect();
                let (mut out16, ow, oh) = render_photo_u16(
                    &loaded.rgb16, loaded.w, loaded.h, &p, &boxes,
                    if lms.is_empty() { None } else { Some(lms.as_slice()) }, None, ref_stats,
                );
                if dst_cs != ColorSpace::Srgb {
                    out16 = convert_u16(&out16, ColorSpace::Srgb, dst_cs);
                }
                Ok((out16, ow, oh))
            });
            let ok_cnt = results.iter().filter(|(_, r)| r.is_ok()).count();
            self.status = format!("Wyeksportowano {ok_cnt}/{} zdjęć do {}", targets.len(), out_dir.display());
        }
        self.settings.export = self.export_opts.clone();
        let _ = self.settings.save();
    }

    /// Build BGU transfer preview cache from `(orig_path, ai_path)` for `Grading z AI`.
    pub fn build_ai_transfer(&mut self, ctx: &egui::Context) {
        let (Some(op), Some(ap)) = (self.ai_orig_path.clone(), self.ai_grade_path.clone()) else {
            return;
        };
        let Ok(orig) = load_preview_u8(&op, 1000, self.raw_profile()) else { return };
        let Ok(ai_img) = load_preview_u8(&ap, 1000, self.raw_profile()) else { return };
        let (w, h) = (orig.w, orig.h);
        let orig_f: Vec<f32> = orig.rgb8.iter().map(|&v| v as f32 / 255.0).collect();

        // Bilinearly match AI image to orig preview dimensions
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
            self.tex_ai_res = Some(ctx.load_texture("ai_res_tex", cimg, egui::TextureOptions::LINEAR));
        }
    }
}
