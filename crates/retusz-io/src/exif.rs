//! Pure-Rust EXIF orientation & basic camera metadata parser for JPEG and TIFF/DNG streams,
//! plus lossless pixel orientation transform (`1..=8`) for 8-bit and 16-bit RGB buffers.
//! Author: Jack4B.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExifMeta {
    pub orientation: u16, // EXIF tag 0x0112: 1..=8 (1 = Normal)
    pub make: Option<String>,
    pub model: Option<String>,
}

fn read_u16(b: &[u8], off: usize, le: bool) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(if le { u16::from_le_bytes([s[0], s[1]]) } else { u16::from_be_bytes([s[0], s[1]]) })
}

fn read_u32(b: &[u8], off: usize, le: bool) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(if le {
        u32::from_le_bytes([s[0], s[1], s[2], s[3]])
    } else {
        u32::from_be_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn parse_tiff_ifd0(tiff: &[u8]) -> ExifMeta {
    let mut meta = ExifMeta { orientation: 1, make: None, model: None };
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
    for i in 0..count {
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
            0x010F | 0x0110 if typ == 2 && cnt > 0 && cnt <= 128 => {
                let slice = if cnt <= 4 {
                    tiff.get(e + 8..e + 8 + cnt)
                } else {
                    read_u32(tiff, e + 8, le).and_then(|off| tiff.get(off as usize..off as usize + cnt))
                };
                if let Some(raw) = slice {
                    let s = String::from_utf8_lossy(raw).trim_matches('\0').trim().to_string();
                    if !s.is_empty() {
                        if tag == 0x010F {
                            meta.make = Some(s);
                        } else {
                            meta.model = Some(s);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    meta
}

/// Extract EXIF metadata (orientation, make, model) from JPEG or TIFF/DNG raw bytes.
pub fn parse_exif_from_bytes(bytes: &[u8]) -> ExifMeta {
    if bytes.len() < 12 {
        return ExifMeta { orientation: 1, ..Default::default() };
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
    ExifMeta { orientation: 1, ..Default::default() }
}

/// Apply lossless EXIF orientation (`1..=8`) to any interleaved 3-channel RGB slice (`u8` or `u16`).
pub fn apply_orientation<T: Copy + Default>(rgb: &[T], w: usize, h: usize, orientation: u16) -> (Vec<T>, usize, usize) {
    if w == 0 || h == 0 || rgb.len() != w * h * 3 || orientation <= 1 || orientation > 8 {
        return (rgb.to_vec(), w, h);
    }
    let (nw, nh) = if (5..=8).contains(&orientation) { (h, w) } else { (w, h) };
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
