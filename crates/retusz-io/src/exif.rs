//! Pure-Rust EXIF orientation & rich camera shooting metadata parser (IFD0 + ExifIFD)
//! for JPEG and TIFF/DNG/RAW streams, plus lossless pixel orientation transform (`1..=8`)
//! for 8-bit and 16-bit RGB buffers.
//! Author: Jack4B.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExifMeta {
    pub orientation: u16, // EXIF tag 0x0112: 1..=8 (1 = Normal)
    pub make: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub lens_model: Option<String>,
    #[serde(default)]
    pub iso: Option<u32>,
    #[serde(default)]
    pub f_number: Option<f32>,
    #[serde(default)]
    pub exposure_time: Option<f32>, // seconds (e.g. 0.002 = 1/500 s)
    #[serde(default)]
    pub focal_length_mm: Option<f32>,
    #[serde(default)]
    pub date_time: Option<String>,
}

impl ExifMeta {
    /// Human-readable darkroom EXIF strip, e.g. `"85 mm · f/1.8 · 1/500 s · ISO 100"`.
    pub fn shooting_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(fl) = self.focal_length_mm {
            if fl > 0.5 && fl < 5000.0 {
                if (fl - fl.round()).abs() < 0.05 {
                    parts.push(format!("{:.0} mm", fl));
                } else {
                    parts.push(format!("{:.1} mm", fl));
                }
            }
        }
        if let Some(f) = self.f_number {
            if f > 0.5 && f < 128.0 {
                parts.push(format!("f/{:.1}", f));
            }
        }
        if let Some(t) = self.exposure_time {
            if t > 0.0 {
                if t >= 0.5 {
                    parts.push(format!("{:.1} s", t));
                } else {
                    let denom = (1.0 / t).round().max(1.0) as u32;
                    parts.push(format!("1/{denom} s"));
                }
            }
        }
        if let Some(iso) = self.iso {
            if iso > 0 {
                parts.push(format!("ISO {iso}"));
            }
        }
        parts.join(" · ")
    }

    /// Compact camera + lens description, e.g. `"Sony ILCE-7M4 · FE 85mm F1.8"`.
    pub fn camera_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        match (&self.make, &self.model) {
            (Some(mk), Some(md)) => {
                if md.to_lowercase().starts_with(&mk.to_lowercase()) {
                    parts.push(md.clone());
                } else {
                    parts.push(format!("{mk} {md}"));
                }
            }
            (None, Some(md)) => parts.push(md.clone()),
            (Some(mk), None) => parts.push(mk.clone()),
            (None, None) => {}
        }
        if let Some(ref lens) = self.lens_model {
            if !lens.is_empty() {
                parts.push(lens.clone());
            }
        }
        parts.join(" · ")
    }
}

fn read_u16(b: &[u8], off: usize, le: bool) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(if le {
        u16::from_le_bytes([s[0], s[1]])
    } else {
        u16::from_be_bytes([s[0], s[1]])
    })
}

fn read_u32(b: &[u8], off: usize, le: bool) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(if le {
        u32::from_le_bytes([s[0], s[1], s[2], s[3]])
    } else {
        u32::from_be_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn read_rational_f32(tiff: &[u8], off: usize, le: bool) -> Option<f32> {
    let num = read_u32(tiff, off, le)?;
    let den = read_u32(tiff, off + 4, le)?;
    if den == 0 {
        None
    } else {
        Some(num as f32 / den as f32)
    }
}

fn read_ascii(tiff: &[u8], entry_off: usize, cnt: usize, le: bool) -> Option<String> {
    if cnt == 0 || cnt > 256 {
        return None;
    }
    let slice = if cnt <= 4 {
        tiff.get(entry_off + 8..entry_off + 8 + cnt)
    } else {
        read_u32(tiff, entry_off + 8, le)
            .and_then(|off| tiff.get(off as usize..off as usize + cnt))
    }?;
    let s = String::from_utf8_lossy(slice)
        .trim_matches('\0')
        .trim()
        .to_string();
    if s.is_empty() { None } else { Some(s) }
}

fn parse_exif_subifd(tiff: &[u8], ifd_off: usize, le: bool, meta: &mut ExifMeta) {
    let Some(count) = read_u16(tiff, ifd_off, le).map(|v| v as usize) else {
        return;
    };
    for i in 0..count.min(256) {
        let e = ifd_off + 2 + i * 12;
        let Some(tag) = read_u16(tiff, e, le) else { break };
        let Some(typ) = read_u16(tiff, e + 2, le) else { break };
        let Some(cnt) = read_u32(tiff, e + 4, le).map(|v| v as usize) else { break };
        match tag {
            // ExposureTime (RATIONAL, type 5)
            0x829A if typ == 5 && cnt >= 1 => {
                if let Some(off) = read_u32(tiff, e + 8, le).map(|v| v as usize) {
                    if let Some(val) = read_rational_f32(tiff, off, le) {
                        if val > 0.0 && val < 3600.0 {
                            meta.exposure_time = Some(val);
                        }
                    }
                }
            }
            // FNumber (RATIONAL, type 5)
            0x829D if typ == 5 && cnt >= 1 => {
                if let Some(off) = read_u32(tiff, e + 8, le).map(|v| v as usize) {
                    if let Some(val) = read_rational_f32(tiff, off, le) {
                        if val > 0.5 && val < 128.0 {
                            meta.f_number = Some(val);
                        }
                    }
                }
            }
            // ISOSpeedRatings / PhotographicSensitivity (SHORT=3 or LONG=4)
            0x8827 | 0x8833 => {
                if typ == 3 {
                    if let Some(v) = read_u16(tiff, e + 8, le) {
                        if v > 0 {
                            meta.iso = Some(v as u32);
                        }
                    }
                } else if typ == 4 {
                    if let Some(v) = read_u32(tiff, e + 8, le) {
                        if v > 0 && v < 10_000_000 {
                            meta.iso = Some(v);
                        }
                    }
                }
            }
            // FocalLength (RATIONAL, type 5)
            0x920A if typ == 5 && cnt >= 1 => {
                if let Some(off) = read_u32(tiff, e + 8, le).map(|v| v as usize) {
                    if let Some(val) = read_rational_f32(tiff, off, le) {
                        if val > 0.5 && val < 5000.0 {
                            meta.focal_length_mm = Some(val);
                        }
                    }
                }
            }
            // DateTimeOriginal (ASCII, type 2)
            0x9003 if typ == 2 => {
                if let Some(s) = read_ascii(tiff, e, cnt, le) {
                    meta.date_time = Some(s);
                }
            }
            // LensModel (ASCII, type 2)
            0xA434 if typ == 2 => {
                if let Some(s) = read_ascii(tiff, e, cnt, le) {
                    meta.lens_model = Some(s);
                }
            }
            _ => {}
        }
    }
}

fn parse_tiff_ifd0(tiff: &[u8]) -> ExifMeta {
    let mut meta = ExifMeta {
        orientation: 1,
        ..Default::default()
    };
    if tiff.len() < 8 {
        return meta;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return meta,
    };
    let Some(ifd_off) = read_u32(tiff, 4, le).map(|v| v as usize) else {
        return meta;
    };
    let Some(count) = read_u16(tiff, ifd_off, le).map(|v| v as usize) else {
        return meta;
    };
    let mut exif_ifd_off: Option<usize> = None;
    for i in 0..count.min(256) {
        let e = ifd_off + 2 + i * 12;
        let Some(tag) = read_u16(tiff, e, le) else { break };
        let Some(typ) = read_u16(tiff, e + 2, le) else { break };
        let Some(cnt) = read_u32(tiff, e + 4, le).map(|v| v as usize) else { break };
        match tag {
            0x0112 if typ == 3 => {
                if let Some(o) = read_u16(tiff, e + 8, le) {
                    if (1..=8).contains(&o) {
                        meta.orientation = o;
                    }
                }
            }
            0x010F if typ == 2 => {
                meta.make = read_ascii(tiff, e, cnt, le);
            }
            0x0110 if typ == 2 => {
                meta.model = read_ascii(tiff, e, cnt, le);
            }
            0x0132 if typ == 2 && meta.date_time.is_none() => {
                meta.date_time = read_ascii(tiff, e, cnt, le);
            }
            // ExifIFDPointer (LONG, type 4)
            0x8769 if typ == 4 => {
                if let Some(off) = read_u32(tiff, e + 8, le).map(|v| v as usize) {
                    if off > 0 && off < tiff.len() {
                        exif_ifd_off = Some(off);
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(off) = exif_ifd_off {
        parse_exif_subifd(tiff, off, le, &mut meta);
    }
    meta
}

/// Extract EXIF metadata (orientation, make, model, lens, ISO, aperture, shutter, focal length, date)
/// from JPEG or TIFF/DNG raw bytes.
pub fn parse_exif_from_bytes(bytes: &[u8]) -> ExifMeta {
    if bytes.len() < 12 {
        return ExifMeta {
            orientation: 1,
            ..Default::default()
        };
    }
    // Direct TIFF / DNG / NEF / CR2 header
    if &bytes[0..2] == b"II" || &bytes[0..2] == b"MM" {
        return parse_tiff_ifd0(bytes);
    }
    // JPEG APP1 Exif header
    if bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 4 < bytes.len() {
            if bytes[i] != 0xFF {
                break;
            }
            let marker = bytes[i + 1];
            if marker == 0xDA || marker == 0xD9 {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if seg_len < 2 || i + 2 + seg_len > bytes.len() {
                break;
            }
            if marker == 0xE1 && seg_len > 8 && &bytes[i + 4..i + 10] == b"Exif\0\0" {
                return parse_tiff_ifd0(&bytes[i + 10..i + 2 + seg_len]);
            }
            i += 2 + seg_len;
        }
    }
    ExifMeta {
        orientation: 1,
        ..Default::default()
    }
}

/// Apply lossless EXIF orientation (`1..=8`) to any interleaved 3-channel RGB slice (`u8` or `u16`).
pub fn apply_orientation<T: Copy + Default>(
    rgb: &[T],
    w: usize,
    h: usize,
    orientation: u16,
) -> (Vec<T>, usize, usize) {
    if w == 0 || h == 0 || rgb.len() != w * h * 3 || orientation <= 1 || orientation > 8 {
        return (rgb.to_vec(), w, h);
    }
    let (nw, nh) = if (5..=8).contains(&orientation) {
        (h, w)
    } else {
        (w, h)
    };
    let mut out = vec![T::default(); nw * nh * 3];
    for y in 0..h {
        for x in 0..w {
            let (nx, ny) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (h - 1 - y, x),
                7 => (h - 1 - y, w - 1 - x),
                8 => (y, w - 1 - x),
                _ => (x, y),
            };
            let si = (y * w + x) * 3;
            let di = (ny * nw + nx) * 3;
            out[di] = rgb[si];
            out[di + 1] = rgb[si + 1];
            out[di + 2] = rgb[si + 2];
        }
    }
    (out, nw, nh)
}
