//! Persistent studio application settings (`%LOCALAPPDATA%\Retusz\settings.json`).
//! Fully compatible with the existing JSON format from Retusz v0.9.4.
//! Author: Jack4B.

use crate::export::ExportOptions;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const MAX_RECENT_FOLDERS: usize = 12;

fn default_jpg_quality() -> u8 { 95 }
fn default_output_subfolder() -> String { "Retusz".to_string() }
fn default_preview_side() -> u32 { 1600 }
fn default_method() -> String { "ai".to_string() }
fn default_device() -> String { "auto".to_string() }
fn default_view() -> String { "auto".to_string() }
fn default_raw_profile() -> String { "camera".to_string() }
fn default_window_mode() -> String { "maximized".to_string() }
fn default_open_panels() -> Vec<String> {
    vec!["Podstawowe".to_string(), "Portret 3D".to_string()]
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
            device: "auto".to_string(),
            default_view: "auto".to_string(),
            raw_profile: "camera".to_string(),
            window_mode: "maximized".to_string(),
            open_panels: default_open_panels(),
            export: ExportOptions::default(),
        }
    }
}

impl Settings {
    pub fn default_config_path() -> PathBuf {
        let base = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .unwrap_or_else(|| PathBuf::from("."));
        base.join("Retusz").join("settings.json")
    }

    pub fn add_recent_folder(&mut self, folder: &Path) {
        if !folder.is_dir() {
            return;
        }
        let canon = fs::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf());
        let sp = canon.to_string_lossy().into_owned();
        self.last_folder = sp.clone();
        let mut cleaned = vec![sp];
        for item in &self.recent_folders {
            let p = PathBuf::from(item);
            let rp = fs::canonicalize(&p)
                .unwrap_or(p)
                .to_string_lossy()
                .into_owned();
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
        if !matches!(self.device.as_str(), "auto" | "ocl" | "gpu" | "cpu") {
            self.device = "auto".to_string();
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

    pub fn load_from_path(path: &Path) -> Self {
        let loaded = fs::read_to_string(path)
            .ok()
            .and_then(|txt| serde_json::from_str::<Settings>(&txt).ok())
            .unwrap_or_default();
        loaded.sanitized()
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
