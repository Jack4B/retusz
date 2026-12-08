//! Studio photo export engine: genuine 16-bit TIFF (`tiff16`), genuine 16-bit PNG (`png16`),
//! 8-bit PNG (`png8`), high-quality JPEG (`jpg`), and WebP (`webp`), with linear-light resizing,
//! halo-free output sharpening, and parallel Rayon batch export.
//! Originals are strictly read-only.
//! Author: Jack4B.

use crate::color::{lin_to_srgb_scalar, srgb_to_lin_scalar};
use crate::detail::apply_detail_u16;
use image::{codecs::jpeg::JpegEncoder, ColorType, ImageBuffer, Rgb};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, BufWriter};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    Jpg,
    Png8,
    Png16,
    Tiff16,
    WebP,
}

impl Default for ExportFormat {
    fn default() -> Self {
        Self::Jpg
    }
}

impl ExportFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Jpg => "jpg",
            Self::Png8 | Self::Png16 => "png",
            Self::Tiff16 => "tif",
            Self::WebP => "webp",
        }
    }

    pub fn is_16bit(self) -> bool {
        matches!(self, Self::Png16 | Self::Tiff16)
    }
}

fn default_quality() -> u8 { 95 }
fn default_suffix() -> String { "_retusz".to_string() }
fn default_color_space() -> String { "srgb".to_string() }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportOptions {
    #[serde(default)]
    pub format: ExportFormat,
    #[serde(default = "default_quality")]
    pub quality: u8,
    #[serde(default)]
    pub long_edge: u32, // 0 = original resolution
    #[serde(default)]
    pub sharpen_output: f32, // 0.0..1.0 halo-free output sharpen
    #[serde(default = "default_color_space")]
    pub color_space: String, // "srgb" | "p3" | "adobe"
    #[serde(default = "default_suffix")]
    pub suffix: String,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            format: ExportFormat::Jpg,
            quality: 95,
            long_edge: 0,
            sharpen_output: 0.0,
            color_space: "srgb".to_string(),
            suffix: "_retusz".to_string(),
        }
    }
}

/// High-quality linear-light 16-bit image resize (zero gamma-darkening halos on fine hair/edges).
pub fn resize_linear_u16(
    rgb16: &[u16],
    w: usize,
    h: usize,
    nw: usize,
    nh: usize,
) -> (Vec<u16>, usize, usize) {
    if w == 0 || h == 0 || nw == 0 || nh == 0 || (w == nw && h == nh) {
        return (rgb16.to_vec(), w, h);
    }
    let inv65535 = 1.0 / 65535.0f32;
    let mut lin = vec![0.0f32; w * h * 3];
    lin.par_chunks_mut(3)
        .zip(rgb16.par_chunks(3))
        .for_each(|(dst, src)| {
            dst[0] = srgb_to_lin_scalar(src[0] as f32 * inv65535);
            dst[1] = srgb_to_lin_scalar(src[1] as f32 * inv65535);
            dst[2] = srgb_to_lin_scalar(src[2] as f32 * inv65535);
        });

    // Separable horizontal -> vertical box/tent filter (area averaging on downsample, bilinear on upsample)
    let mut tmp = vec![0.0f32; nw * h * 3];
    let sx = w as f32 / nw as f32;
    tmp.par_chunks_mut(nw * 3).enumerate().for_each(|(y, dst_row)| {
        let src_row = &lin[y * w * 3..(y + 1) * w * 3];
        if sx > 1.0 {
            for x in 0..nw {
                let x0 = (x as f32 * sx).floor() as usize;
                let x1 = (((x + 1) as f32 * sx).ceil() as usize).min(w).max(x0 + 1);
                let mut acc = [0.0f32; 3];
                let mut wsum = 0.0f32;
                let left = x as f32 * sx;
                let right = (x + 1) as f32 * sx;
                for xx in x0..x1 {
                    let ov = ((xx + 1) as f32).min(right) - (xx as f32).max(left);
                    if ov > 0.0 {
                        acc[0] += src_row[xx * 3] * ov;
                        acc[1] += src_row[xx * 3 + 1] * ov;
                        acc[2] += src_row[xx * 3 + 2] * ov;
                        wsum += ov;
                    }
                }
                let inv = 1.0 / wsum.max(1e-6);
                dst_row[x * 3] = acc[0] * inv;
                dst_row[x * 3 + 1] = acc[1] * inv;
                dst_row[x * 3 + 2] = acc[2] * inv;
            }
        } else {
            for x in 0..nw {
                let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let t = fx - x0 as f32;
                for c in 0..3 {
                    dst_row[x * 3 + c] = src_row[x0 * 3 + c] * (1.0 - t) + src_row[x1 * 3 + c] * t;
                }
            }
        }
    });

    let mut out16 = vec![0u16; nw * nh * 3];
    let sy = h as f32 / nh as f32;
    out16.par_chunks_mut(nw * 3).enumerate().for_each(|(y, dst_row)| {
        if sy > 1.0 {
            let y0 = (y as f32 * sy).floor() as usize;
            let y1 = (((y + 1) as f32 * sy).ceil() as usize).min(h).max(y0 + 1);
            let top = y as f32 * sy;
            let bot = (y + 1) as f32 * sy;
            for x in 0..nw {
                let mut acc = [0.0f32; 3];
                let mut wsum = 0.0f32;
                for yy in y0..y1 {
                    let ov = ((yy + 1) as f32).min(bot) - (yy as f32).max(top);
                    if ov > 0.0 {
                        let i = (yy * nw + x) * 3;
                        acc[0] += tmp[i] * ov;
                        acc[1] += tmp[i + 1] * ov;
                        acc[2] += tmp[i + 2] * ov;
                        wsum += ov;
                    }
                }
                let inv = 1.0 / wsum.max(1e-6);
                for c in 0..3 {
                    let s = lin_to_srgb_scalar((acc[c] * inv).clamp(0.0, 1.0));
                    dst_row[x * 3 + c] = (s * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            }
        } else {
            let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let t = fy - y0 as f32;
            for x in 0..nw {
                let i0 = (y0 * nw + x) * 3;
                let i1 = (y1 * nw + x) * 3;
                for c in 0..3 {
                    let v = tmp[i0 + c] * (1.0 - t) + tmp[i1 + c] * t;
                    let s = lin_to_srgb_scalar(v.clamp(0.0, 1.0));
                    dst_row[x * 3 + c] = (s * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                }
            }
        }
    });
    (out16, nw, nh)
}

/// Export a 16-bit RGB image (`w * h * 3`) according to `ExportOptions`.
/// Preserves true 16-bit precision for `Tiff16` and `Png16`.
pub fn export_photo(
    rgb16: &[u16],
    w: usize,
    h: usize,
    dest: &Path,
    opts: &ExportOptions,
) -> io::Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    // 1. Optional linear-light resize
    let (mut buf16, ow, oh) = if opts.long_edge > 0 && (w.max(h) as u32) > opts.long_edge {
        let sc = opts.long_edge as f32 / w.max(h) as f32;
        let nw = ((w as f32 * sc).round() as usize).max(1);
        let nh = ((h as f32 * sc).round() as usize).max(1);
        resize_linear_u16(rgb16, w, h, nw, nh)
    } else {
        (rgb16.to_vec(), w, h)
    };

    // 2. Optional halo-free output sharpen in 16-bit
    if opts.sharpen_output > 1e-4 {
        buf16 = apply_detail_u16(
            &buf16,
            ow,
            oh,
            None,
            opts.sharpen_output.clamp(0.0, 1.0),
            "edges",
            0.0,
            0.0,
            0.0,
        );
    }

    // 3. Encode to target format
    let to_u8 = |b16: &[u16]| -> Vec<u8> {
        b16.iter().map(|&v| ((v as u32 + 128) / 257).min(255) as u8).collect()
    };

    match opts.format {
        ExportFormat::Tiff16 => {
            let img: ImageBuffer<Rgb<u16>, Vec<u16>> =
                ImageBuffer::from_raw(ow as u32, oh as u32, buf16)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid 16-bit dimensions"))?;
            img.save_with_format(dest, image::ImageFormat::Tiff)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))
        }
        ExportFormat::Png16 => {
            let img: ImageBuffer<Rgb<u16>, Vec<u16>> =
                ImageBuffer::from_raw(ow as u32, oh as u32, buf16)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid 16-bit dimensions"))?;
            img.save_with_format(dest, image::ImageFormat::Png)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))
        }
        ExportFormat::Png8 => {
            let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                ImageBuffer::from_raw(ow as u32, oh as u32, to_u8(&buf16))
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid 8-bit dimensions"))?;
            img.save_with_format(dest, image::ImageFormat::Png)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))
        }
        ExportFormat::WebP => {
            let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                ImageBuffer::from_raw(ow as u32, oh as u32, to_u8(&buf16))
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid 8-bit dimensions"))?;
            img.save_with_format(dest, image::ImageFormat::WebP)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))
        }
        ExportFormat::Jpg => {
            let raw8 = to_u8(&buf16);
            let f = File::create(dest)?;
            let mut wtr = BufWriter::new(f);
            let mut enc = JpegEncoder::new_with_quality(&mut wtr, opts.quality.clamp(60, 100));
            enc.encode(&raw8, ow as u32, oh as u32, ColorType::Rgb8.into())
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))
        }
    }
}

/// Parallel multi-core Rayon batch export helper.
pub fn export_batch_parallel<F>(
    items: &[PathBuf],
    out_dir: &Path,
    opts: &ExportOptions,
    render_fn: F,
) -> Vec<(PathBuf, io::Result<PathBuf>)>
where
    F: Fn(&Path) -> io::Result<(Vec<u16>, usize, usize)> + Sync,
{
    let _ = fs::create_dir_all(out_dir);
    items
        .par_iter()
        .map(|src| {
            let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("photo");
            let dest = out_dir.join(format!("{}{}.{}", stem, opts.suffix, opts.format.extension()));
            let res = render_fn(src).and_then(|(buf16, w, h)| {
                export_photo(&buf16, w, h, &dest, opts)?;
                Ok(dest)
            });
            (src.clone(), res)
        })
        .collect()
}
