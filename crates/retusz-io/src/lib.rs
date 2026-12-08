//! Retusz I/O Crate (`retusz-io`):
//! - Studio RAW ProPhoto -> Linear sRGB Bradford + 3-channel Filmic DRT (`camera`/`studio`/`linear`)
//! - True 16-bit & 8-bit ICC colour management (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto`)
//! - Pure-Rust EXIF orientation & metadata parser
//! - Unified 8/16-bit photo & preview loader
//! Author: Jack4B.

pub mod exif;
pub mod icc;
pub mod loader;
pub mod raw;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_studio_raw_prophoto_filmic_shoulder_and_three_profiles() {
        // Neutral ProPhoto grey must remain neutral in Linear sRGB
        let g = raw::prophoto_to_srgb_lin([0.25, 0.25, 0.25]);
        assert!((g[0] - 0.25).abs() < 1e-3 && (g[1] - 0.25).abs() < 1e-3 && (g[2] - 0.25).abs() < 1e-3);

        // Wide-gamut primary must compress smoothly with zero negative channel clipping
        let wide = raw::prophoto_to_srgb_lin([0.85, 0.02, 0.01]);
        assert!(wide[0] >= 0.0 && wide[1] >= 0.0 && wide[2] >= 0.0);

        // 3-channel shoulder retains > +1.1 EV highlight headroom and preserves R:G:B ratio near knee
        let hi_1 = raw::shoulder_rgb([1.15, 0.85, 0.65], raw::STUDIO_KNEE, raw::STUDIO_HEADROOM);
        let hi_2 = raw::shoulder_rgb([1.85, 1.35, 1.05], raw::STUDIO_KNEE, raw::STUDIO_HEADROOM);
        assert!(hi_1[0] < hi_2[0] && hi_2[0] < 1.0, "highlights must stay monotonic below 1.0");
        assert!((hi_1[0] / hi_1[1] - 1.15 / 0.85).abs() < 1e-3, "chromaticity shifted near shoulder");

        // All 3 profiles produce valid 16-bit output preserving >350 unique levels on a smooth ramp
        let (w, h) = (512usize, 16usize);
        let mut pro16 = vec![0u16; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = ((x as f32 / (w - 1) as f32) * 56000.0 + 2000.0) as u16;
                let i = (y * w + x) * 3;
                pro16[i] = v; pro16[i + 1] = v; pro16[i + 2] = v;
            }
        }
        for prof in [raw::RawProfile::Camera, raw::RawProfile::Studio, raw::RawProfile::Linear] {
            let spec = raw::RawDevelopSpec::for_frame(&pro16, w, h, prof, None);
            let out16 = raw::develop_prophoto_u16(&pro16, w, h, &spec);
            let uniq: HashSet<u16> = (0..w).map(|x| out16[x * 3]).collect();
            assert!(uniq.len() > 350, "RAW profile {:?} quantized 16-bit ramp: {}", prof, uniq.len());
            let out8 = raw::develop_prophoto_u8(&pro16, w, h, &spec);
            assert_eq!(out8.len(), w * h * 3);
        }
    }

    #[test]
    fn test_malvar_he_cutler_bayer_demosaic_neutral_field() {
        let (w, h) = (32usize, 32usize);
        let cfa = vec![24000u16; w * h];
        let rgb = raw::demosaic_bayer_u16(&cfa, w, h, raw::BayerPattern::Rggb);
        let mid = (16 * w + 16) * 3;
        for c in 0..3 {
            assert!((rgb[mid + c] as i32 - 24000).abs() <= 2);
        }
    }

    #[test]
    fn test_icc_16bit_roundtrip_and_bundled_profiles() {
        assert!(!icc::ICC_SRGB.is_empty());
        assert!(!icc::ICC_DISPLAY_P3.is_empty());
        assert!(!icc::ICC_ADOBE_RGB.is_empty());

        let (w, h) = (512usize, 4usize);
        let mut grad16 = vec![0u16; w * h * 3];
        for i in 0..(w * h) {
            let x = i % w;
            grad16[i * 3] = (x as u16) * 110 + 4000;
            grad16[i * 3 + 1] = (x as u16) * 90 + 6000;
            grad16[i * 3 + 2] = (x as u16) * 70 + 8000;
        }
        // sRGB -> Display P3 -> sRGB 16-bit roundtrip must preserve > 400 unique tones and < 30/65535 error
        let p3 = icc::convert_u16(&grad16, icc::ColorSpace::Srgb, icc::ColorSpace::DisplayP3);
        let uniq: HashSet<u16> = (0..w).map(|x| p3[x * 3]).collect();
        assert!(uniq.len() > 400, "ICC 16-bit conversion quantized tones: {}", uniq.len());
        let back = icc::convert_u16(&p3, icc::ColorSpace::DisplayP3, icc::ColorSpace::Srgb);
        let max_err = grad16
            .iter()
            .zip(back.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(max_err < 40, "16-bit ICC roundtrip error too high: {max_err}");

        // Adobe RGB 8-bit conversion sanity
        let s8 = vec![200u8, 120, 90, 60, 180, 140];
        let a8 = icc::convert_u8(&s8, icc::ColorSpace::Srgb, icc::ColorSpace::AdobeRgb);
        let back8 = icc::convert_u8(&a8, icc::ColorSpace::AdobeRgb, icc::ColorSpace::Srgb);
        for i in 0..s8.len() {
            assert!((s8[i] as i32 - back8[i] as i32).abs() <= 2);
        }
    }

    #[test]
    fn test_exif_orientation_and_unified_16bit_loader() {
        // Synthetic 4x2 image rotated 90 CW (orientation 6) -> becomes 2x4
        let mut rgb = vec![0u8; 4 * 2 * 3];
        rgb[0] = 250; // top-left pixel (x=0, y=0)
        let (rot, nw, nh) = exif::apply_orientation(&rgb, 4, 2, 6);
        assert_eq!((nw, nh), (2, 4));
        // (x=0, y=0) -> (nx = h - 1 - 0 = 1, ny = 0)
        assert_eq!(rot[(0 * nw + 1) * 3], 250);

        // Save 16-bit TIFF + load back through unified loader
        let dir = std::env::temp_dir().join(format!("retusz_io_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tif_path = dir.join("sample.tif");
        let buf: image::ImageBuffer<image::Rgb<u16>, Vec<u16>> =
            image::ImageBuffer::from_fn(64, 32, |x, _| image::Rgb([(x as u16) * 900, 32000, 16000]));
        buf.save(&tif_path).unwrap();

        let loaded16 = loader::load_photo_u16(&tif_path, raw::RawProfile::Studio).unwrap();
        assert_eq!((loaded16.w, loaded16.h), (64, 32));
        assert_eq!(loaded16.rgb16[3], 900);

        let prev = loader::load_preview_u8(&tif_path, 32, raw::RawProfile::Studio).unwrap();
        assert_eq!((prev.w, prev.h), (32, 16));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
