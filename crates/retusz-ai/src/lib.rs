//! Retusz AI Engine Crate (`retusz-ai`):
//! - Verified ONNX model registry & pure-Rust SHA-256 integrity verification (`models`)
//! - Portrait face detection, 5-point anatomical verification & cross-tile NMS (`faces`)
//! - 3D Portrait Depth Estimation & pseudo-depth fallback (`depth`)
//! Author: Jack4B.

pub mod depth;
pub mod faces;
pub mod inpaint_ai;
pub mod models;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_sha256_rfc_and_bundled_onnx_models_integrity() {
        // FIPS 180-4 empty & "abc" test vectors
        let h_empty = models::Sha256::new().finalize_hex();
        assert_eq!(h_empty, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        let mut h_abc = models::Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(h_abc.finalize_hex(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

        // Verify real bundled ONNX models in repository!
        let repo_models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../retusz/assets/models");
        let reg = models::ModelRegistry::with_dirs(vec![repo_models]);
        for spec in models::ALL_MODELS {
            let found = reg.find_verified(spec);
            assert!(found.is_some(), "bundled model {} failed SHA-256 verification!", spec.filename);
        }
    }

    #[test]
    fn test_face_detection_fallback_landmark_verification_and_nms() {
        let (w, h) = (160usize, 160usize);
        let mut rgb = vec![0u8; w * h * 3];
        for px in rgb.chunks_exact_mut(3) {
            px[0] = 55; px[1] = 82; px[2] = 112;
        }
        // Synthetic portrait face ellipse
        for y in 30..122 {
            for x in 46..114 {
                let dx = (x as f32 - 80.0) / 34.0;
                let dy = (y as f32 - 76.0) / 46.0;
                if dx * dx + dy * dy <= 1.0 {
                    let i = (y * w + x) * 3;
                    rgb[i] = 204; rgb[i + 1] = 158; rgb[i + 2] = 134;
                }
            }
        }
        let dets = faces::detect_faces_fallback(&rgb, w, h);
        assert_eq!(dets.len(), 1, "expected 1 detected face, got {}", dets.len());
        let d = dets[0];
        assert!(faces::verify_face_landmarks(&rgb, w, h, d.box_px, &d.landmarks));

        // Duplicate overlapping candidate must be deduplicated by NMS
        let mut dup = d;
        dup.score = 0.60;
        let kept = faces::nms_detections(&[d, dup], 0.42);
        assert_eq!(kept.len(), 1);
    }

    #[test]
    fn test_depth_nchw_preprocessing_and_luma_face_prior_fallback() {
        let (w, h) = (160usize, 120usize);
        let mut rgb = vec![40u8; w * h * 3];
        for y in 25..95 {
            for x in 50..110 {
                let i = (y * w + x) * 3;
                rgb[i] = 200; rgb[i + 1] = 160; rgb[i + 2] = 135;
            }
        }
        let (tensor, nw, nh) = depth::preprocess_depth_nchw(&rgb, w, h, 280);
        assert_eq!(nw % 14, 0);
        assert_eq!(nh % 14, 0);
        assert_eq!(tensor.len(), 3 * nw * nh);

        let faces_n = [[50.0 / w as f32, 25.0 / h as f32, 60.0 / w as f32, 70.0 / h as f32]];
        let dmap = depth::depth_luma_fallback(&rgb, w, h, &faces_n);
        assert_eq!(dmap.len(), w * h);
        let face_d = dmap[60 * w + 80];
        let bg_d = dmap[5 * w + 5];
        assert!(face_d > bg_d + 0.4, "face depth {face_d} should stand out above bg {bg_d}");
    }

    #[test]
    fn test_inpaint_tile_512_extraction_and_studio_removal() {
        let (w, h) = (128usize, 128usize);
        let mut rgb = vec![110u8; w * h * 3];
        for y in 48..72 {
            for x in 48..72 {
                let i = (y * w + x) * 3;
                rgb[i] = 240; rgb[i + 1] = 20; rgb[i + 2] = 20;
            }
        }
        let op = retusz_core::inpaint::ObjectRemovalOp {
            shapes: vec![retusz_core::inpaint::ObjectShape::Rect {
                x0: 48.0 / 128.0,
                y0: 48.0 / 128.0,
                x1: 72.0 / 128.0,
                y1: 72.0 / 128.0,
            }],
            mode: retusz_core::inpaint::InpaintMode::PatchMatch,
            dilate_px: 2.0,
            seed: 1,
        };
        let tile = inpaint_ai::prepare_inpaint_tile_512(&rgb, w, h, &op).unwrap();
        assert_eq!(tile.image_nchw.len(), 3 * 512 * 512);
        assert_eq!(tile.mask_nchw.len(), 512 * 512);
        assert!(tile.mask_nchw.iter().any(|&v| v > 0.5));
        let cleaned = inpaint_ai::remove_objects_studio_u8(&rgb, w, h, &[op]);
        let ci = (60 * w + 60) * 3;
        assert!((cleaned[ci] as i32 - 110).abs() < 15);
    }
}
