//! Cross-engine parity & speed benchmark for Retusz 1.0 (`retusz-core`).
//! Usage:
//!   bench_parity bench                           # 1600x1200 speed benchmark (8-bit + 16-bit)
//!   bench_parity render <in.png> <params.json> <out.png>  # Render with exact Params JSON for ΔE parity check
//! Author: Jack4B.

use retusz_core::params::Params;
use retusz_core::pipeline::{build_studio_luts, render_photo_cpu, render_photo_u16};
use std::env;
use std::fs;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("render") && args.len() >= 5 {
        let img = image::open(&args[2]).expect("open input").to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let p_txt = fs::read_to_string(&args[3]).expect("read params json");
        let p: Params = serde_json::from_str(&p_txt).expect("parse params json");
        let t0 = Instant::now();
        let (out, ow, oh) = render_photo_cpu(img.as_raw(), w, h, &p, &[], None, None);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let out_img = image::RgbImage::from_raw(ow as u32, oh as u32, out).expect("buf");
        out_img.save(&args[4]).expect("save output");
        println!("RUST_RENDER_MS={:.2}", dt_ms);
        return;
    }

    // Default: 1600x1200 interactive & 16-bit benchmark
    let (w, h) = (1600usize, 1200usize);
    let mut rgb8 = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            rgb8[i] = ((x * 255) / w) as u8;
            rgb8[i + 1] = ((y * 255) / h) as u8;
            rgb8[i + 2] = (((x + y) * 127) / (w + h)) as u8;
        }
    }
    let mut p = Params::clean_original(None);
    p.exposure = 0.25;
    p.contrast = 0.18;
    p.brightness = 0.10;
    p.highlights = -0.25;
    p.shadows = 0.20;
    p.temp = 0.15;
    p.tint = 0.04;
    p.vibrance = 0.22;
    p.shadow_tone = -0.15;
    p.highlight_tone = 0.20;
    p.hsl_green = -0.35;
    p.hsl_blue = 0.25;
    p.vignette = -0.15;

    let t_lut = Instant::now();
    let _ = build_studio_luts(&p, None, None);
    let lut_ms = t_lut.elapsed().as_secs_f64() * 1000.0;

    let t8 = Instant::now();
    let _ = render_photo_cpu(&rgb8, w, h, &p, &[], None, None);
    let r8_ms = t8.elapsed().as_secs_f64() * 1000.0;

    let rgb16: Vec<u16> = rgb8.iter().map(|&v| (v as u16) * 257).collect();
    let t16 = Instant::now();
    let _ = render_photo_u16(&rgb16, w, h, &p, &[], None, None, None);
    let r16_ms = t16.elapsed().as_secs_f64() * 1000.0;

    println!(
        "BENCH 1600x1200: dual_lut={:.2} ms | render_u8={:.2} ms | render_u16={:.2} ms",
        lut_ms, r8_ms, r16_ms
    );
}
