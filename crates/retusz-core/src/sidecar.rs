//! Series management (`retusz-seria.json`) and per-photo non-destructive overrides (`*.retusz.json`).
//! Strictly isolates per-photo metadata (`flag`, `rating`, `angle`, `crop`, `strokes`, `heal_strokes`,
//! `mask_strokes`, `reference_path`, `ref_colorchecker`) when syncing across a photo series.
//! Originals remain 100% read-only.
//! Author: Jack4B.

use crate::params::{sidecar_path, Params};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const SERIES_FILE: &str = "retusz-seria.json";
pub const VERSION: u32 = 1;

const IMAGE_EXTS: &[&str] = &[
    "jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp", "cr2", "cr3", "nef", "arw", "raf", "dng",
    "orf", "rw2", "pef", "srw",
];

fn default_version() -> u32 {
    VERSION
}
fn default_app() -> String {
    "Retusz".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SeriesJson {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default = "default_app")]
    app: String,
    #[serde(default)]
    reference: Option<String>,
    #[serde(default)]
    ref_colorchecker: bool,
    #[serde(default)]
    reference_bank: Vec<String>,
    #[serde(default)]
    params: Params,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OverrideJson {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default = "default_app")]
    app: String,
    #[serde(default)]
    photo: Option<String>,
    #[serde(default)]
    params: Params,
}

fn write_json_atomic<T: Serialize>(path: &Path, data: &T) -> io::Result<()> {
    let mut tmp_os = path.as_os_str().to_owned();
    tmp_os.push(".tmp");
    let tmp = PathBuf::from(tmp_os);
    let txt = serde_json::to_string_pretty(data)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::write(&tmp, txt)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Non-destructive folder series state (`<folder>/retusz-seria.json` + `<photo>.retusz.json`).
#[derive(Debug, Clone)]
pub struct Series {
    pub folder: PathBuf,
    pub reference: Option<PathBuf>,
    pub ref_colorchecker: bool,
    pub reference_bank: Vec<PathBuf>,
    pub params: Params,
}

impl Series {
    /// Load or initialize a `Series` for `folder`.
    pub fn load(folder: &Path) -> Self {
        let mut ser = Self {
            folder: folder.to_path_buf(),
            reference: None,
            ref_colorchecker: false,
            reference_bank: Vec::new(),
            params: Params::default(),
        };
        let sp = folder.join(SERIES_FILE);
        if let Ok(txt) = fs::read_to_string(&sp) {
            if let Ok(d) = serde_json::from_str::<SeriesJson>(&txt) {
                if let Some(ref_str) = d.reference {
                    let rp = PathBuf::from(ref_str);
                    ser.reference = Some(if rp.is_absolute() { rp } else { folder.join(rp) });
                }
                ser.ref_colorchecker = d.ref_colorchecker;
                for item in d.reference_bank {
                    let bp = PathBuf::from(item);
                    let resolved = if bp.is_absolute() { bp } else { folder.join(bp) };
                    if !ser.reference_bank.contains(&resolved) {
                        ser.reference_bank.push(resolved);
                    }
                }
                if let Some(ref r) = ser.reference {
                    if !ser.reference_bank.contains(r) {
                        ser.reference_bank.insert(0, r.clone());
                    }
                }
                let mut p = d.params.clamped();
                p.strip_per_photo();
                ser.params = p;
            }
        }
        ser
    }

    fn rel_or_abs(&self, path: &Path) -> String {
        let f_abs = fs::canonicalize(&self.folder).unwrap_or_else(|_| self.folder.clone());
        let p_abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Ok(rel) = p_abs.strip_prefix(&f_abs) {
            rel.to_string_lossy().into_owned()
        } else {
            p_abs.to_string_lossy().into_owned()
        }
    }

    pub fn add_to_reference_bank(&mut self, path: &Path) -> PathBuf {
        let p = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.folder.join(path)
        };
        let p_canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        let exists = self
            .reference_bank
            .iter()
            .any(|b| fs::canonicalize(b).unwrap_or_else(|_| b.clone()) == p_canon);
        if !exists {
            self.reference_bank.push(p.clone());
        }
        p
    }

    /// Resolve effective `(reference_path, is_colorchecker)` for a specific photo.
    pub fn effective_reference_for(
        &self,
        photo: &Path,
        params: Option<&Params>,
    ) -> (Option<PathBuf>, bool) {
        let owned;
        let p = match params {
            Some(pr) => pr,
            None => {
                owned = self.params_for(photo);
                &owned
            }
        };
        if let Some(ref rp) = p.reference_path {
            if rp == "__none__" {
                return (None, false);
            }
            let path = PathBuf::from(rp);
            let full = if path.is_absolute() {
                path
            } else {
                self.folder.join(path)
            };
            if full.exists() {
                return (Some(full), p.ref_colorchecker);
            }
        }
        (self.reference.clone(), self.ref_colorchecker)
    }

    pub fn save(&mut self) -> io::Result<()> {
        if let Some(r) = self.reference.clone() {
            self.add_to_reference_bank(&r);
        }
        let reference = self.reference.as_ref().map(|r| self.rel_or_abs(r));
        let reference_bank: Vec<String> = self
            .reference_bank
            .iter()
            .map(|b| self.rel_or_abs(b))
            .collect();
        let mut p = self.params.clone().clamped();
        p.strip_per_photo();
        let payload = SeriesJson {
            version: VERSION,
            app: "Retusz".to_string(),
            reference,
            ref_colorchecker: self.ref_colorchecker,
            reference_bank,
            params: p,
        };
        write_json_atomic(&self.folder.join(SERIES_FILE), &payload)
    }

    pub fn has_override(&self, photo: &Path) -> bool {
        sidecar_path(photo).exists()
    }

    pub fn params_for(&self, photo: &Path) -> Params {
        if let Ok(txt) = fs::read_to_string(sidecar_path(photo)) {
            if let Ok(ov) = serde_json::from_str::<OverrideJson>(&txt) {
                return ov.params.clamped();
            }
        }
        self.params.clone().clamped()
    }

    pub fn set_override(&mut self, photo: &Path, params: &Params) -> io::Result<()> {
        let mut p = params.clone().clamped();
        if let Some(ref rp) = p.reference_path.clone() {
            if rp != "__none__" {
                let path = PathBuf::from(rp);
                let full = if path.is_absolute() {
                    path
                } else {
                    self.folder.join(path)
                };
                if full.exists() {
                    self.add_to_reference_bank(&full);
                    p.reference_path = Some(self.rel_or_abs(&full));
                }
            }
        }
        let payload = OverrideJson {
            version: VERSION,
            app: "Retusz".to_string(),
            photo: photo.file_name().and_then(|s| s.to_str()).map(String::from),
            params: p,
        };
        write_json_atomic(&sidecar_path(photo), &payload)
    }

    pub fn clear_override(&self, photo: &Path) {
        let _ = fs::remove_file(sidecar_path(photo));
    }

    /// Synchronize global tonal/colour/portrait settings across series defaults and all overridden photos
    /// while strictly preserving every photo's own `flag`, `rating`, `angle`, `crop`, `strokes`,
    /// `heal_strokes`, `mask_strokes`, and `reference_path`.
    pub fn sync_from_params(&mut self, photos: &[PathBuf], source: &Params) -> io::Result<()> {
        self.params.copy_global_from(source);
        self.params.strip_per_photo();
        self.save()?;
        for ph in photos {
            if self.has_override(ph) {
                let mut cur = self.params_for(ph);
                cur.copy_global_from(source);
                self.set_override(ph, &cur)?;
            }
        }
        Ok(())
    }

    /// Discover current folder, immediate subfolders, and sibling folders that contain photos.
    pub fn discover_workspace_folders(
        folder: &Path,
        output_subfolder: &str,
    ) -> Vec<(PathBuf, usize)> {
        let cur = fs::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf());
        let out_low = if output_subfolder.is_empty() {
            "retusz".to_string()
        } else {
            output_subfolder.to_ascii_lowercase()
        };
        let mut cands = vec![cur.clone()];
        if let Ok(rd) = fs::read_dir(&cur) {
            let mut subs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| !n.starts_with('.') && n.to_ascii_lowercase() != out_low)
                            .unwrap_or(false)
                })
                .collect();
            subs.sort();
            for s in subs {
                let canon = fs::canonicalize(&s).unwrap_or(s);
                if !cands.contains(&canon) {
                    cands.push(canon);
                }
            }
        }
        if let Some(parent) = cur.parent() {
            if parent != cur {
                if let Ok(rd) = fs::read_dir(parent) {
                    let mut sibs: Vec<PathBuf> = rd
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            p.is_dir()
                                && p.file_name()
                                    .and_then(|n| n.to_str())
                                    .map(|n| !n.starts_with('.') && n.to_ascii_lowercase() != out_low)
                                    .unwrap_or(false)
                        })
                        .collect();
                    sibs.sort();
                    for s in sibs {
                        let canon = fs::canonicalize(&s).unwrap_or(s);
                        if !cands.contains(&canon) {
                            cands.push(canon);
                        }
                    }
                }
            }
        }
        let mut out = Vec::new();
        for d in cands {
            let count = count_images_in_dir(&d);
            if count > 0 || d == cur {
                out.push((d, count));
            }
        }
        out
    }
}

/// List supported image files directly inside `dir` (sorted).
pub fn list_images_in_dir(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() {
                if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    if IMAGE_EXTS.contains(&ext.to_ascii_lowercase().as_str()) {
                        files.push(p);
                    }
                }
            }
        }
    }
    files.sort();
    files
}

fn count_images_in_dir(dir: &Path) -> usize {
    list_images_in_dir(dir).len()
}
