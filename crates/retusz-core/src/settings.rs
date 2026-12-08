//! Persistent studio application settings (`%LOCALAPPDATA%\Retusz\settings.json`).
//! 100% backwards-compatible tolerant reader for Retusz v0.x (Python) & v1.x (Rust) `settings.json`,
//! preserving `last_folder`, `recent_folders`, `raw_profile`, `export`, and Hybrid CPU+GPU engine choice.
//! Author: Jack4B.

use crate::export::{ExportFormat, ExportOptions};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const MAX_RECENT_FOLDERS: usize = 12;

fn default_jpg_quality() -> u8 { 95 }
fn default_output_subfolder() -> String { "Retusz".to_string() }
fn default_preview_side() -> u32 { 1600 }
fn default_method() -> String { "ai".to_string() }
fn default_device() -> String { "hybrid".to_string() }
fn default_view() -> String { "auto".to_string() }
fn default_raw_profile() -> String { "camera".to_string() }
fn default_window_mode() -> String { "maximized".to_string() }
fn default_open_panels() -> Vec<String> {
    vec!["Podstawowe".to_string(), "Portret 3D".to_string()]
}

/// Strip Windows `\\?\` extended-length prefix produced by `fs::canonicalize` so paths match Python & UI cleanly.
pub fn clean_path(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        p.to_path_buf()
    }
}

pub fn canonical_clean(p: &Path) -> PathBuf {
    clean_path(&fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default = "default_jpg_quality")]
    pub jpg_quality: u8,
    #[serde(default = "default_output_subfolder")]
    pub output_subfolder: String,
    #[serde(default = "default_preview_side")]
    pub preview_side: u32,
    #[serde(default = "default_method")]
    pub method: String,
    #[serde(default)]
    pub show_mask: bool,
    #[serde(default)]
    pub asked_download: bool,
    #[serde(default)]
    pub last_folder: String,
    #[serde(default)]
    pub recent_folders: Vec<String>,
    /// Compute engine: `"hybrid"` (CPU Rayon + GPU display — best for Intel iGPU!), `"gpu"` (wgpu compute), `"cpu"` (CPU only).
    #[serde(default = "default_device")]
    pub device: String,
    #[serde(default = "default_view")]
    pub default_view: String,
    #[serde(default = "default_raw_profile")]
    pub raw_profile: String,
    #[serde(default = "default_window_mode")]
    pub window_mode: String,
    #[serde(default = "default_open_panels")]
    pub open_panels: Vec<String>,
    #[serde(default)]
    pub export: ExportOptions,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            jpg_quality: 95,
            output_subfolder: "Retusz".to_string(),
            preview_side: 1600,
            method: "ai".to_string(),
            show_mask: false,
            asked_download: false,
            last_folder: String::new(),
            recent_folders: Vec::new(),
            device: "hybrid".to_string(),
            default_view: "auto".to_string(),
            raw_profile: "camera".to_string(),
            window_mode: "maximized".to_string(),
            open_panels: default_open_panels(),
            export: ExportOptions::default(),
        }
    }
}

impl Settings {
    /// Locate `settings.json` identically to Python `retusz/paths.py::data_dir()`.
    pub fn default_config_path() -> PathBuf {
        if let Some(env) = std::env::var_os("RETUSZ_HOME") {
            return PathBuf::from(env).join("settings.json");
        }
        if cfg!(windows) {
            let base = std::env::var_os("LOCALAPPDATA")
                .or_else(|| std::env::var_os("APPDATA"))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            return base.join("Retusz").join("settings.json");
        }
        // Linux / macOS: check Python's ~/.local/share/retusz/settings.json first, then ~/.config/Retusz/settings.json
        let py_dir = std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
            .map(|b| b.join("retusz").join("settings.json"));
        if let Some(ref p) = py_dir {
            if p.is_file() {
                return p.clone();
            }
        }
        let rs_dir = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".config").join("Retusz").join("settings.json"));
        if let Some(ref p) = rs_dir {
            if p.is_file() {
                return p.clone();
            }
        }
        py_dir.or(rs_dir).unwrap_or_else(|| PathBuf::from("settings.json"))
    }

    pub fn add_recent_folder(&mut self, folder: &Path) {
        if !folder.is_dir() {
            return;
        }
        let canon = canonical_clean(folder);
        let sp = canon.to_string_lossy().into_owned();
        self.last_folder = sp.clone();
        let mut cleaned = vec![sp];
        for item in &self.recent_folders {
            let p = PathBuf::from(item);
            let rp = canonical_clean(&p).to_string_lossy().into_owned();
            if !cleaned.contains(&rp) {
                cleaned.push(rp);
            }
            if cleaned.len() >= MAX_RECENT_FOLDERS {
                break;
            }
        }
        self.recent_folders = cleaned;
    }

    pub fn sanitized(mut self) -> Self {
        self.jpg_quality = self.jpg_quality.clamp(60, 100);
        // Map legacy Python device values ("auto", "ocl") to fast Intel-iGPU-friendly "hybrid"
        if matches!(self.device.as_str(), "auto" | "ocl" | "") {
            self.device = "hybrid".to_string();
        }
        if !matches!(self.device.as_str(), "hybrid" | "gpu" | "cpu") {
            self.device = "hybrid".to_string();
        }
        if !matches!(
            self.default_view.as_str(),
            "auto" | "Wynik" | "Przed | Po" | "Z wzorcem" | "Podział"
        ) {
            self.default_view = "auto".to_string();
        }
        if !matches!(self.raw_profile.as_str(), "camera" | "studio" | "linear") {
            self.raw_profile = "camera".to_string();
        }
        if !matches!(self.window_mode.as_str(), "maximized" | "fullscreen" | "windowed") {
            self.window_mode = "maximized".to_string();
        }
        if self.open_panels.is_empty() {
            self.open_panels = default_open_panels();
        }
        self.recent_folders.retain(|s| !s.trim().is_empty());
        self.recent_folders.truncate(MAX_RECENT_FOLDERS);
        if !self.last_folder.is_empty() && !self.recent_folders.contains(&self.last_folder) {
            let p = PathBuf::from(&self.last_folder);
            if p.is_dir() {
                self.recent_folders.insert(0, self.last_folder.clone());
                self.recent_folders.truncate(MAX_RECENT_FOLDERS);
            }
        }
        self
    }

    /// Tolerant field-by-field parser accepting BOTH Python v0.9.x (`export.format = "png"`,
    /// `export.profile = "keep"`, `export.sharpen = "screen"`) AND Rust v1.x JSON without ever
    /// discarding `last_folder` or `recent_folders`!
    pub fn from_json_str_tolerant(txt: &str) -> Self {
        if let Ok(s) = serde_json::from_str::<Settings>(txt) {
            return s.sanitized();
        }
        let mut s = Self::default();
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(txt) else {
            return s;
        };
        if let Some(q) = map.get("jpg_quality").and_then(|v| v.as_u64()) {
            s.jpg_quality = q.clamp(60, 100) as u8;
        }
        if let Some(v) = map.get("output_subfolder").and_then(|v| v.as_str()) {
            if !v.trim().is_empty() {
                s.output_subfolder = v.to_string();
            }
        }
        if let Some(v) = map.get("preview_side").and_then(|v| v.as_u64()) {
            s.preview_side = (v as u32).clamp(800, 2400);
        }
        if let Some(v) = map.get("method").and_then(|v| v.as_str()) {
            s.method = v.to_string();
        }
        if let Some(v) = map.get("show_mask").and_then(|v| v.as_bool()) {
            s.show_mask = v;
        }
        if let Some(v) = map.get("asked_download").and_then(|v| v.as_bool()) {
            s.asked_download = v;
        }
        if let Some(v) = map.get("last_folder").and_then(|v| v.as_str()) {
            s.last_folder = clean_path(Path::new(v)).to_string_lossy().into_owned();
        }
        if let Some(arr) = map.get("recent_folders").and_then(|v| v.as_array()) {
            s.recent_folders = arr
                .iter()
                .filter_map(|v| v.as_str())
                .map(|st| clean_path(Path::new(st)).to_string_lossy().into_owned())
                .collect();
        }
        if let Some(v) = map.get("device").and_then(|v| v.as_str()) {
            s.device = v.to_string();
        }
        if let Some(v) = map.get("default_view").and_then(|v| v.as_str()) {
            s.default_view = v.to_string();
        }
        if let Some(v) = map.get("raw_profile").and_then(|v| v.as_str()) {
            s.raw_profile = v.to_string();
        }
        if let Some(v) = map.get("window_mode").and_then(|v| v.as_str()) {
            s.window_mode = v.to_string();
        }
        if let Some(arr) = map.get("open_panels").and_then(|v| v.as_array()) {
            let panels: Vec<String> = arr
                .iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect();
            if !panels.is_empty() {
                s.open_panels = panels;
            }
        }
        if let Some(Value::Object(exp)) = map.get("export") {
            let mut eo = ExportOptions::default();
            if let Some(f) = exp.get("format").and_then(|v| v.as_str()) {
                eo.format = match f.trim().to_ascii_lowercase().as_str() {
                    "tiff16" | "tif" | "tiff" => ExportFormat::Tiff16,
                    "png16" => ExportFormat::Png16,
                    "png" | "png8" => ExportFormat::Png8,
                    "webp" => ExportFormat::WebP,
                    _ => ExportFormat::Jpg,
                };
            }
            if let Some(q) = exp.get("quality").and_then(|v| v.as_u64()) {
                eo.quality = q.clamp(60, 100) as u8;
            }
            if let Some(le) = exp.get("long_edge").and_then(|v| v.as_u64()) {
                eo.long_edge = le as u32;
            }
            if let Some(suf) = exp.get("suffix").and_then(|v| v.as_str()) {
                eo.suffix = suf.to_string();
            }
            if let Some(cs) = exp
                .get("color_space")
                .or_else(|| exp.get("profile"))
                .and_then(|v| v.as_str())
            {
                eo.color_space = match cs.trim().to_ascii_lowercase().as_str() {
                    "p3" | "display_p3" | "displayp3" => "p3".to_string(),
                    "adobergb" | "adobe_rgb" | "adobe" => "adobergb".to_string(),
                    _ => "srgb".to_string(),
                };
            }
            if let Some(sh) = exp.get("sharpen_output").and_then(|v| v.as_f64()) {
                eo.sharpen_output = (sh as f32).clamp(0.0, 1.0);
            } else if let Some(sh_s) = exp.get("sharpen").and_then(|v| v.as_str()) {
                eo.sharpen_output = match sh_s {
                    "screen" => 0.35,
                    "print" => 0.65,
                    _ => 0.0,
                };
            }
            s.export = eo;
        }
        s.sanitized()
    }

    pub fn load_from_path(path: &Path) -> Self {
        fs::read_to_string(path)
            .map(|txt| Self::from_json_str_tolerant(&txt))
            .unwrap_or_default()
            .sanitized()
    }

    pub fn load() -> Self {
        Self::load_from_path(&Self::default_config_path())
    }

    pub fn save_to_path(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let txt = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(path, txt)
    }

    pub fn save(&self) -> io::Result<()> {
        self.save_to_path(&Self::default_config_path())
    }
}
