//! Series management (`retusz-seria.json`) and per-photo non-destructive overrides (`*.retusz.json`).
//! 100% tolerant loader for BOTH legacy Python v0.x AND Rust v1.x sidecar databases:
//! - Preserves exact series `reference`, `reference_bank`, `ref_colorchecker`, and per-photo `reference_path`
//!   (`"__none__"` = standalone, relative or absolute Windows/POSIX paths without `\\?\` prefix issues).
//! - Provides OKLab perceptual signature matching for `Auto-dopasuj wzorce z puli (AI)`.
//! - Originals remain 100% read-only.
//! Author: Jack4B.

use crate::color::srgb_to_lin;
use crate::params::{sidecar_path, Params};
use crate::settings::{canonical_clean, clean_path};
use crate::tone::lin_to_oklab;
use serde::{Deserialize, Serialize};
use serde_json::Value;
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

/// Resolve a stored reference path string (handling Windows backslashes and relative paths cleanly).
fn resolve_ref_path(folder: &Path, raw: &str) -> PathBuf {
    let normalized = if cfg!(windows) {
        raw.to_string()
    } else {
        raw.replace('\\', "/")
    };
    let p = PathBuf::from(&normalized);
    if p.is_absolute() {
        clean_path(&p)
    } else {
        clean_path(&folder.join(p))
    }
}

/// Tolerantly parse `Params` from a `serde_json::Value`, stripping any `null` fields that
/// legacy Python sidecars might serialize (e.g., `"crop": null`, `"strokes": null`, `"rating": null`)
/// so a single unexpected field can NEVER discard a photo's or series's settings!
pub fn parse_params_tolerant(val: &Value) -> Params {
    if let Ok(p) = serde_json::from_value::<Params>(val.clone()) {
        return p.clamped();
    }
    let Value::Object(src) = val else {
        return Params::default();
    };
    // Strip null fields and sanitize arrays so serde fills safe defaults for missing/null keys
    let mut cleaned = serde_json::Map::new();
    for (k, v) in src {
        if v.is_null() {
            continue;
        }
        if matches!(k.as_str(), "hsl_hue" | "hsl_sat" | "hsl_lum") {
            if let Some(arr) = v.as_array() {
                let mut fixed = vec![Value::from(0.0); 8];
                for (i, item) in arr.iter().take(8).enumerate() {
                    if let Some(f) = item.as_f64() {
                        fixed[i] = Value::from(f);
                    }
                }
                cleaned.insert(k.clone(), Value::Array(fixed));
            }
            continue;
        }
        cleaned.insert(k.clone(), v.clone());
    }
    if let Ok(p) = serde_json::from_value::<Params>(Value::Object(cleaned.clone())) {
        return p.clamped();
    }
    // Ultra-safe fallback: remove complex vector fields if an old Python stroke tuple differed,
    // preserving every tonal/colour/portrait slider and `reference_path`!
    for key in [
        "strokes",
        "heal_strokes",
        "mask_strokes",
        "object_removals",
        "local_masks",
        "curve",
        "cc_measured",
    ] {
        cleaned.remove(key);
    }
    serde_json::from_value::<Params>(Value::Object(cleaned))
        .unwrap_or_default()
        .clamped()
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
    /// Load or initialize a `Series` for `folder` (100% compatible with Python v0.x `retusz-seria.json`).
    pub fn load(folder: &Path) -> Self {
        let clean_folder = canonical_clean(folder);
        let mut ser = Self {
            folder: clean_folder.clone(),
            reference: None,
            ref_colorchecker: false,
            reference_bank: Vec::new(),
            params: Params::default(),
        };
        let sp = clean_folder.join(SERIES_FILE);
        let Ok(txt) = fs::read_to_string(&sp) else {
            return ser;
        };
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&txt) else {
            return ser;
        };

        if let Some(ref_str) = map.get("reference").and_then(|v| v.as_str()) {
            if !ref_str.trim().is_empty() && ref_str != "__none__" {
                ser.reference = Some(resolve_ref_path(&clean_folder, ref_str));
            }
        }
        ser.ref_colorchecker = map
            .get("ref_colorchecker")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if let Some(bank) = map.get("reference_bank").and_then(|v| v.as_array()) {
            for item in bank {
                if let Some(s) = item.as_str() {
                    if s.trim().is_empty() || s == "__none__" {
                        continue;
                    }
                    let resolved = resolve_ref_path(&clean_folder, s);
                    if !ser.reference_bank.iter().any(|b| canonical_clean(b) == canonical_clean(&resolved)) {
                        ser.reference_bank.push(resolved);
                    }
                }
            }
        }
        if let Some(ref r) = ser.reference {
            if !ser.reference_bank.iter().any(|b| canonical_clean(b) == canonical_clean(r)) {
                ser.reference_bank.insert(0, r.clone());
            }
        }
        if let Some(pv) = map.get("params") {
            let mut p = parse_params_tolerant(pv);
            p.strip_per_photo();
            ser.params = p;
        }
        ser
    }

    fn rel_or_abs(&self, path: &Path) -> String {
        let f_abs = canonical_clean(&self.folder);
        let p_abs = canonical_clean(path);
        if let Ok(rel) = p_abs.strip_prefix(&f_abs) {
            rel.to_string_lossy().into_owned()
        } else {
            p_abs.to_string_lossy().into_owned()
        }
    }

    pub fn add_to_reference_bank(&mut self, path: &Path) -> PathBuf {
        let p = if path.is_absolute() {
            clean_path(path)
        } else {
            clean_path(&self.folder.join(path))
        };
        let p_canon = canonical_clean(&p);
        let exists = self
            .reference_bank
            .iter()
            .any(|b| canonical_clean(b) == p_canon);
        if !exists {
            self.reference_bank.push(p.clone());
        }
        p
    }

    /// Resolve effective `(reference_path, is_colorchecker)` for a specific photo:
    /// - `params.reference_path == "__none__"` -> `(None, false)` (standalone edit for this photo)
    /// - `params.reference_path` set -> `(Some(resolved_path), params.ref_colorchecker)`
    /// - otherwise -> `(self.reference, self.ref_colorchecker)`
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
            if !rp.trim().is_empty() {
                let full = resolve_ref_path(&self.folder, rp);
                if full.exists() {
                    return (Some(full), p.ref_colorchecker);
                }
            }
        }
        let valid_series_ref = self.reference.as_ref().filter(|r| r.exists()).cloned();
        (valid_series_ref, self.ref_colorchecker)
    }

    /// Human-readable short Polish label describing which reference applies to `photo`.
    pub fn reference_label_for(&self, photo: &Path) -> String {
        let p = self.params_for(photo);
        if let Some(ref rp) = p.reference_path {
            if rp == "__none__" {
                return "Samodzielna edycja".into();
            }
            let full = resolve_ref_path(&self.folder, rp);
            let nm = full.file_name().and_then(|s| s.to_str()).unwrap_or(rp);
            return format!("Własny: {nm}");
        }
        if let Some(ref r) = self.reference {
            let nm = r.file_name().and_then(|s| s.to_str()).unwrap_or("wzorzec");
            return format!("Seria: {nm}");
        }
        "Samodzielna edycja".into()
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

    /// Tolerant per-photo sidecar loader (100% compatible with Python v0.x `*.retusz.json`).
    pub fn params_for(&self, photo: &Path) -> Params {
        if let Ok(txt) = fs::read_to_string(sidecar_path(photo)) {
            if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&txt) {
                if let Some(pv) = map.get("params") {
                    return parse_params_tolerant(pv);
                }
            }
        }
        self.params.clone().clamped()
    }

    pub fn set_override(&mut self, photo: &Path, params: &Params) -> io::Result<()> {
        let mut p = params.clone().clamped();
        if let Some(ref rp) = p.reference_path.clone() {
            if rp != "__none__" && !rp.trim().is_empty() {
                let full = resolve_ref_path(&self.folder, rp);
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
    /// `heal_strokes`, `mask_strokes`, `object_removals`, and `reference_path`.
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
        let cur = canonical_clean(folder);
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
                let canon = canonical_clean(&s);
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
                        let canon = canonical_clean(&s);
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

/// 12-D perceptual OKLab luminance & chromaticity signature for `Auto-dopasuj wzorce z puli (AI)`.
pub fn oklab_signature(rgb8: &[u8], w: usize, h: usize) -> [f32; 12] {
    let n = (w * h).max(1);
    let mut ls = Vec::with_capacity(n);
    let (mut sa, mut sb, mut sa2, mut sb2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut cl, mut ca, mut cb, mut ccnt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (cy0, cy1) = (h / 4, (3 * h / 4).max(h / 4 + 1));
    let (cx0, cx1) = (w / 4, (3 * w / 4).max(w / 4 + 1));
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let ok = lin_to_oklab(srgb_to_lin([
                rgb8[i] as f32 / 255.0,
                rgb8[i + 1] as f32 / 255.0,
                rgb8[i + 2] as f32 / 255.0,
            ]));
            let l = ok[0];
            let a = ok[1] * 3.2;
            let b = ok[2] * 3.2;
            ls.push(l);
            sa += a as f64;
            sb += b as f64;
            sa2 += (a as f64) * (a as f64);
            sb2 += (b as f64) * (b as f64);
            if y >= cy0 && y < cy1 && x >= cx0 && x < cx1 {
                cl += l as f64;
                ca += a as f64;
                cb += b as f64;
                ccnt += 1.0;
            }
        }
    }
    let l_mean = ls.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let l_std = (ls.iter().map(|&v| (v as f64 - l_mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    ls.sort_by(|a, b| a.total_cmp(b));
    let p15 = ls[(n * 15) / 100];
    let p50 = ls[n / 2];
    let p85 = ls[(n * 85) / 100];
    let am = sa / n as f64;
    let bm = sb / n as f64;
    let a_std = (sa2 / n as f64 - am * am).max(0.0).sqrt();
    let b_std = (sb2 / n as f64 - bm * bm).max(0.0).sqrt();
    let cc = ccnt.max(1.0);
    [
        l_mean as f32,
        l_std as f32,
        p15,
        p50,
        p85,
        am as f32,
        a_std as f32,
        bm as f32,
        b_std as f32,
        (cl / cc) as f32,
        (ca / cc) as f32,
        (cb / cc) as f32,
    ]
}

/// List supported image files directly inside `dir` (sorted, clean non-verbatim paths).
pub fn list_images_in_dir(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = clean_path(&e.path());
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
