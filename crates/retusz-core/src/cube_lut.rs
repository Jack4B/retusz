//! Standard `.cube` 3D LUT parser and cached loader (IRIDAS / open `.cube` specification).
//! Supports `LUT_3D_SIZE` (2..=65), `DOMAIN_MIN`, `DOMAIN_MAX`, `TITLE`, and `#` comments,
//! evaluated via exact tetrahedral interpolation (`Lut3D::sample_tetra`) and folded into
//! the studio 3D LUT with 0 ms per-pixel overhead.
//! Author: Jack4B.

use crate::color::Lut3D;
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

/// Parsed `.cube` 3D LUT with optional input domain normalization.
#[derive(Debug, Clone)]
pub struct CubeLut {
    pub title: Option<String>,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub lut: Lut3D,
}

impl CubeLut {
    /// Parse a `.cube` 3D LUT from text.
    /// Per `.cube` specification, rows iterate with Red varying fastest, then Green, then Blue.
    pub fn parse_str(text: &str) -> io::Result<Self> {
        let mut title: Option<String> = None;
        let mut size: Option<usize> = None;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut rows: Vec<[f32; 3]> = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("TITLE") {
                let t = rest.trim().trim_matches('"').trim();
                if !t.is_empty() {
                    title = Some(t.to_string());
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let n: usize = rest
                    .trim()
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Niepoprawny LUT_3D_SIZE"))?;
                if !(2..=65).contains(&n) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Rozmiar LUT_3D_SIZE poza zakresem 2..=65: {n}"),
                    ));
                }
                size = Some(n);
                rows.reserve(n * n * n);
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                let vals: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|s| s.parse::<f32>().ok())
                    .collect();
                if vals.len() >= 3 {
                    domain_min = [vals[0], vals[1], vals[2]];
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                let vals: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|s| s.parse::<f32>().ok())
                    .collect();
                if vals.len() >= 3 {
                    domain_max = [vals[0], vals[1], vals[2]];
                }
                continue;
            }
            // Ignore unsupported metadata lines (e.g. LUT_1D_SIZE / LUT_3D_INPUT_RANGE)
            let first = line.as_bytes()[0];
            if first.is_ascii_alphabetic() {
                continue;
            }
            let mut it = line.split_whitespace();
            if let (Some(rs), Some(gs), Some(bs)) = (it.next(), it.next(), it.next()) {
                if let (Ok(r), Ok(g), Ok(b)) = (rs.parse::<f32>(), gs.parse::<f32>(), bs.parse::<f32>()) {
                    rows.push([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]);
                }
            }
        }

        let n = size.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Brak nagłówka LUT_3D_SIZE w pliku .cube")
        })?;
        let expected = n * n * n;
        if rows.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Plik .cube ma {} wpisów, oczekiwano {}", rows.len(), expected),
            ));
        }

        // Convert .cube order (R fastest -> G -> B) into Lut3D order ((ir * n + ig) * n + ib)
        let mut data = vec![[0.0f32; 3]; expected];
        let mut idx = 0usize;
        for ib in 0..n {
            for ig in 0..n {
                for ir in 0..n {
                    data[(ir * n + ig) * n + ib] = rows[idx];
                    idx += 1;
                }
            }
        }

        Ok(Self {
            title,
            domain_min,
            domain_max,
            lut: Lut3D { n, data },
        })
    }

    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::parse_str(&text)
    }

    /// Evaluate the `.cube` 3D LUT at sRGB `[0..1]` using tetrahedral interpolation,
    /// blended by `strength` in `[0..1]`.
    #[inline]
    pub fn sample_blended(&self, srgb: [f32; 3], strength: f32) -> [f32; 3] {
        let w = strength.clamp(0.0, 1.0);
        if w <= 1e-5 {
            return srgb;
        }
        let mut mapped = [0.0f32; 3];
        for c in 0..3 {
            let span = (self.domain_max[c] - self.domain_min[c]).max(1e-6);
            mapped[c] = ((srgb[c] - self.domain_min[c]) / span).clamp(0.0, 1.0);
        }
        let out = self.lut.sample_tetra(mapped);
        if w >= 1.0 - 1e-5 {
            out
        } else {
            [
                srgb[0] + w * (out[0] - srgb[0]),
                srgb[1] + w * (out[1] - srgb[1]),
                srgb[2] + w * (out[2] - srgb[2]),
            ]
        }
    }
}

struct CachedEntry {
    mtime: Option<SystemTime>,
    lut: Arc<CubeLut>,
}

static CUBE_CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedEntry>>> = OnceLock::new();

/// Load and cache a `.cube` 3D LUT by path + modification timestamp (0 ms disk overhead while dragging sliders).
pub fn load_cube_lut_cached(path: &Path) -> io::Result<Arc<CubeLut>> {
    let mtime = fs::metadata(path).ok().and_then(|m| m.modified().ok());
    let cache = CUBE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(entry) = guard.get(path) {
            if entry.mtime == mtime {
                return Ok(Arc::clone(&entry.lut));
            }
        }
    }
    let parsed = Arc::new(CubeLut::load_from_file(path)?);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() > 24 {
            guard.clear();
        }
        guard.insert(
            path.to_path_buf(),
            CachedEntry {
                mtime,
                lut: Arc::clone(&parsed),
            },
        );
    }
    Ok(parsed)
}
