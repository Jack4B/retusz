//! Unified Studio photo loader (`load_photo_u16`, `load_photo_u8`, `load_preview_u8`).
//! Automatically handles EXIF orientation, 16-bit TIFF/PNG preservation, and RAW embedded-preview
//! + Studio RAW DRT development without ever modifying originals.
//! Author: Jack4B.

use crate::exif::{apply_orientation, parse_exif_from_bytes, ExifMeta};
use crate::raw::{
    develop_prophoto_u16, develop_prophoto_u8, extract_embedded_jpeg, is_raw_path, RawDevelopSpec,
    RawProfile,
};
use image::DynamicImage;
use retusz_core::export::resize_linear_u16;
use std::fs;
use std::io;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct LoadedPhoto16 {
    pub rgb16: Vec<u16>,
    pub w: usize,
    pub h: usize,
    pub meta: ExifMeta,
    pub is_raw: bool,
}

#[derive(Debug, Clone)]
pub struct LoadedPhoto8 {
    pub rgb8: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub meta: ExifMeta,
    pub is_raw: bool,
}

fn decode_dynamic_u16(img: DynamicImage) -> (Vec<u16>, usize, usize) {
    let rgb16 = img.to_rgb16();
    let (w, h) = (rgb16.width() as usize, rgb16.height() as usize);
    (rgb16.into_raw(), w, h)
}

/// Load a photo in full 16-bit precision (`u16` 0..65535) with EXIF orientation applied.
/// For RAW/DNG files: decodes 16-bit linear TIFF/DNG frames through `RawProfile` (with embedded JPEG
/// preview calibration when `Camera` profile is selected), or cleanly falls back to the full-size
/// embedded camera JPEG preview for proprietary compressed RAWs when no external decoder is present.
pub fn load_photo_u16(path: &Path, raw_profile: RawProfile) -> io::Result<LoadedPhoto16> {
    let bytes = fs::read(path)?;
    let meta = parse_exif_from_bytes(&bytes);
    let raw_flag = is_raw_path(path);

    if raw_flag {
        let embedded = extract_embedded_jpeg(&bytes)
            .and_then(|j| image::load_from_memory(j).ok())
            .map(|im| im.to_rgb8());

        // Try direct 16-bit TIFF/DNG linear image load first
        if let Ok(dyn_img) = image::load_from_memory(&bytes) {
            let (pro16, w, h) = decode_dynamic_u16(dyn_img);
            let prev_raw = embedded.as_ref().map(|e| e.as_raw().as_slice());
            let spec = RawDevelopSpec::for_frame(&pro16, w, h, raw_profile, prev_raw);
            let dev16 = develop_prophoto_u16(&pro16, w, h, &spec);
            let (oriented, ow, oh) = apply_orientation(&dev16, w, h, meta.orientation);
            return Ok(LoadedPhoto16 { rgb16: oriented, w: ow, h: oh, meta, is_raw: true });
        }

        // Proprietary compressed RAW fallback: decode highest-resolution embedded preview
        if let Some(prev) = embedded {
            let (w, h) = (prev.width() as usize, prev.height() as usize);
            let rgb16: Vec<u16> = prev.as_raw().iter().map(|&v| (v as u16) * 257).collect();
            let (oriented, ow, oh) = apply_orientation(&rgb16, w, h, meta.orientation);
            return Ok(LoadedPhoto16 { rgb16: oriented, w: ow, h: oh, meta, is_raw: true });
        }

        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("Nieobsługiwany strumień RAW: {}", path.display()),
        ));
    }

    let dyn_img = image::load_from_memory(&bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let (raw16, w, h) = decode_dynamic_u16(dyn_img);
    let (oriented, ow, oh) = apply_orientation(&raw16, w, h, meta.orientation);
    Ok(LoadedPhoto16 { rgb16: oriented, w: ow, h: oh, meta, is_raw: false })
}

/// Load a photo as 8-bit RGB (ordered-dithered for RAW, EXIF oriented).
pub fn load_photo_u8(path: &Path, raw_profile: RawProfile) -> io::Result<LoadedPhoto8> {
    let bytes = fs::read(path)?;
    let meta = parse_exif_from_bytes(&bytes);
    let raw_flag = is_raw_path(path);

    if raw_flag {
        let embedded = extract_embedded_jpeg(&bytes)
            .and_then(|j| image::load_from_memory(j).ok())
            .map(|im| im.to_rgb8());
        if let Ok(dyn_img) = image::load_from_memory(&bytes) {
            let (pro16, w, h) = decode_dynamic_u16(dyn_img);
            let prev_raw = embedded.as_ref().map(|e| e.as_raw().as_slice());
            let spec = RawDevelopSpec::for_frame(&pro16, w, h, raw_profile, prev_raw);
            let dev8 = develop_prophoto_u8(&pro16, w, h, &spec);
            let (oriented, ow, oh) = apply_orientation(&dev8, w, h, meta.orientation);
            return Ok(LoadedPhoto8 { rgb8: oriented, w: ow, h: oh, meta, is_raw: true });
        }
        if let Some(prev) = embedded {
            let (w, h) = (prev.width() as usize, prev.height() as usize);
            let (oriented, ow, oh) = apply_orientation(prev.as_raw(), w, h, meta.orientation);
            return Ok(LoadedPhoto8 { rgb8: oriented, w: ow, h: oh, meta, is_raw: true });
        }
    }

    let dyn_img = image::load_from_memory(&bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let (oriented, ow, oh) = apply_orientation(rgb.as_raw(), w, h, meta.orientation);
    Ok(LoadedPhoto8 { rgb8: oriented, w: ow, h: oh, meta, is_raw: raw_flag })
}

/// Load an interactive preview scaled so `max(w, h) <= max_side` in linear light.
pub fn load_preview_u8(path: &Path, max_side: usize, raw_profile: RawProfile) -> io::Result<LoadedPhoto8> {
    let full = load_photo_u16(path, raw_profile)?;
    if full.w.max(full.h) <= max_side || max_side == 0 {
        let rgb8: Vec<u8> = full.rgb16.iter().map(|&v| ((v as u32 + 128) / 257).min(255) as u8).collect();
        return Ok(LoadedPhoto8 { rgb8, w: full.w, h: full.h, meta: full.meta, is_raw: full.is_raw });
    }
    let sc = max_side as f32 / full.w.max(full.h) as f32;
    let nw = ((full.w as f32 * sc).round() as usize).max(1);
    let nh = ((full.h as f32 * sc).round() as usize).max(1);
    let (small16, rw, rh) = resize_linear_u16(&full.rgb16, full.w, full.h, nw, nh);
    let rgb8: Vec<u8> = small16.iter().map(|&v| ((v as u32 + 128) / 257).min(255) as u8).collect();
    Ok(LoadedPhoto8 { rgb8, w: rw, h: rh, meta: full.meta, is_raw: full.is_raw })
}
