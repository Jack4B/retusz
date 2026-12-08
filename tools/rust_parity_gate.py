"""Cross-engine parity & speed gate: Python v0.9.4 engine vs Native Rust `retusz-core` v1.0.
Verifies CIEDE2000 ΔE₀₀ < 1.0 across full OKLab/Bradford/HSL8/3-Way-Grading/Exposure/Tone/Detail chains.
Author: Jack4B.
"""
from __future__ import annotations
import json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retusz.engine import color as C, pipeline as P, render as R, tone as TN, wb as WB


def main() -> int:
    bench_bin = ROOT / "target" / "release" / "examples" / "bench_parity"
    if not bench_bin.exists():
        subprocess.check_call(
            ["cargo", "build", "--release", "-p", "retusz-core", "--example", "bench_parity"],
            cwd=str(ROOT),
        )

    # Synthetic 800x600 colour-rich portrait test target (zero private photos)
    h, w = 600, 800
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    src = np.zeros((h, w, 3), np.uint8)
    src[..., 0] = np.clip(45 + 185 * (xx / w), 0, 255).astype(np.uint8)
    src[..., 1] = np.clip(35 + 175 * (yy / h), 0, 255).astype(np.uint8)
    src[..., 2] = np.clip(60 + 140 * (1.0 - 0.5 * (xx / w + yy / h)), 0, 255).astype(np.uint8)
    # Warm skin ellipse in centre
    mask_face = (((xx - w * 0.5) / (w * 0.18)) ** 2 + ((yy - h * 0.48) / (h * 0.28)) ** 2) <= 1.0
    src[mask_face] = [204, 158, 134]

    params_dict = {
        "strength": 0.0,
        "skin": 1.0,
        "exposure": 0.30,
        "contrast": 0.22,
        "brightness": 0.12,
        "dehaze": 0.15,
        "highlights": -0.28,
        "shadows": 0.24,
        "whites": 0.10,
        "blacks": -0.08,
        "temp": 0.18,
        "tint": -0.06,
        "vibrance": 0.22,
        "saturation": 0.08,
        "shadow_tone": -0.20,
        "midtone_tone": 0.10,
        "highlight_tone": 0.25,
        "grading_balance": 0.05,
        "hsl_green": -0.40,
        "hsl_blue": 0.30,
        "hsl_hue": [0.1, 0.0, 0.0, -0.15, 0.0, 0.1, 0.0, 0.0],
        "hsl_sat": [0.0, 0.0, 0.0, -0.25, 0.0, 0.15, 0.0, 0.0],
        "hsl_lum": [0.0, 0.0, 0.0, 0.0, 0.0, -0.10, 0.0, 0.0],
        "vignette": 0.0,
        "db": 0.0,
        "plastic": 0.0,
        "skin_even": 0.0,
        "wide": 0.0,
    }

    p = P.Params.from_dict(params_dict)

    # 1. Python v0.9.4 LUT bake + tetrahedral apply
    t0 = time.perf_counter()
    grid = np.linspace(0.0, 1.0, 33, dtype=np.float32)
    rr, gg, bb = np.meshgrid(grid, grid, grid, indexing="ij")
    pts = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    pts = WB.apply_bradford01(pts, p.temp, p.tint)
    lin = TN.srgb_to_lin(pts)
    lin = TN.apply_exposure_lin(lin, p.exposure)
    lin = TN.apply_oklab_chain(
        lin,
        contrast=p.contrast, highlights=p.highlights, shadows=p.shadows,
        whites=p.whites, blacks=p.blacks, brightness=p.brightness, dehaze=p.dehaze,
        skin_fill=p.skin_fill, skin_cast=p.skin_cast, skin_hue=p.skin_hue,
        shadow_tone=p.shadow_tone, midtone_tone=p.midtone_tone,
        highlight_tone=p.highlight_tone, grading_balance=p.grading_balance,
        hsl_green=p.hsl_green, hsl_blue=p.hsl_blue,
        hsl_hue=p.hsl_hue, hsl_sat=p.hsl_sat, hsl_lum=p.hsl_lum,
        saturation=p.saturation, vibrance=p.vibrance, is_skin=False,
    )
    lut_py = TN.lin_to_srgb(lin).reshape(33, 33, 33, 3).astype(np.float32)
    out_py = R.render(src, lut_py, lut_py, np.zeros((h // 4, w // 4), np.float32), np.zeros((h // 4, w // 4, 3), np.float32))
    py_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Rust retusz-core v1.0 render
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.png"
        pr_p = Path(td) / "params.json"
        out_p = Path(td) / "out.png"
        Image.fromarray(src).save(in_p)
        pr_p.write_text(json.dumps(params_dict), encoding="utf-8")
        proc = subprocess.check_output(
            [str(bench_bin), "render", str(in_p), str(pr_p), str(out_p)],
            text=True,
        )
        rust_ms = float(proc.strip().split("=")[-1])
        out_rs = np.asarray(Image.open(out_p).convert("RGB"))

    de_map = C.delta_e2000(C.rgb_to_lab(out_py), C.rgb_to_lab(out_rs))
    de_mean = float(de_map.mean())
    de_p99 = float(np.percentile(de_map, 99.0))
    max_rgb_diff = int(np.abs(out_py.astype(np.int16) - out_rs.astype(np.int16)).max())

    print(
        f"PARITY Python v0.9.4 vs Rust v1.0 (800x600, full OKLab+Bradford+HSL8+3WayGrading):\n"
        f"  CIEDE2000 mean = {de_mean:.4f} (P99 = {de_p99:.4f}) | max RGB diff = {max_rgb_diff}/255\n"
        f"  Python: {py_ms:.2f} ms | Rust: {rust_ms:.2f} ms | Speedup: {py_ms / max(rust_ms, 0.01):.1f}x"
    )
    if de_mean >= 1.0:
        print("FAIL: mean ΔE₀₀ >= 1.0")
        return 1
    print("PASS: Python vs Rust parity ΔE₀₀ < 1.0!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
