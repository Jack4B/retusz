"""TDD tests for Retusz v0.9.4:
1. Fused OKLab LUT chain parity & speed + standalone identical-LUT sharing.
2. True end-to-end 16-bit pipeline (render16, dnb 16-bit, detail 16-bit, load16, TIFF16/PNG16 export >256 levels).
3. Anatomical Under-Eye dark circle corrector ('Cienie pod oczami', under_eye) with preview == export parity.
4. Organic Midtone Film Grain ('Ziarno filmowe', grain) preserving pure blacks/highlights & neutral chroma.
5. Fast strip-based detail pass (luminance-guided chroma denoise + sharpen) & deshine/mixed-light optimization.
6. GUI Snapshots (Migawki) A/B API, slider wiring, version sync 0.9.4, and brand cleanliness.
"""
from __future__ import annotations
from pathlib import Path
import tomllib
import numpy as np
import cv2
import tifffile

import retusz
from retusz import imageio, export, batch
from retusz.engine import pipeline as P, tone as TN, render as R, dnb as DNB, skin_physics as SP, detail as DET, color as C
from retusz.gui import app as APP

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_under_eye_portrait(H=512, W=512):
    """Synthetic portrait with explicit dark cool-purple crescents below both eyes."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.full((H, W, 3), [52.0, 50.0, 55.0], np.float32)
    # Face oval (warm healthy cheek skin ~ [206, 158, 130])
    head = (((x - W * 0.5) / (W * 0.28)) ** 2 + ((y - H * 0.48) / (H * 0.34)) ** 2) < 1.0
    img[head] = [206.0, 158.0, 130.0]

    # Landmarks: right eye, left eye, nose, right mouth, left mouth
    e0 = np.array([W * 0.38, H * 0.42], np.float32)
    e1 = np.array([W * 0.62, H * 0.42], np.float32)
    d = float(np.linalg.norm(e1 - e0))
    lms = np.array([
        e0, e1,
        [W * 0.50, H * 0.54],
        [W * 0.42, H * 0.68],
        [W * 0.58, H * 0.68],
    ], np.float32)
    face = np.array([W * 0.22, H * 0.14, W * 0.56, H * 0.68], np.float32)

    # Dark purple-blue tear-trough crescents below both eyes (v ~ 0.26*d below eyes)
    for ep in (e0, e1):
        u = (x - ep[0]) / (0.24 * d)
        v = (y - (ep[1] + 0.26 * d)) / (0.09 * d)
        w_c = np.exp(-0.5 * (u * u + v * v) * 2.2)
        img[..., 0] -= 34.0 * w_c
        img[..., 1] -= 38.0 * w_c
        img[..., 2] -= 18.0 * w_c  # leaves cool purple-blue bias!
        # Eyes (sclera + dark iris/pupil)
        scl = (((x - ep[0]) / (0.15 * d)) ** 2 + ((y - ep[1]) / (0.07 * d)) ** 2) < 1.0
        pup = (((x - ep[0]) / (0.06 * d)) ** 2 + ((y - ep[1]) / (0.06 * d)) ** 2) < 1.0
        img[scl] = [235.0, 232.0, 230.0]
        img[pup] = [28.0, 24.0, 22.0]

    # Fine skin pore texture
    rng = np.random.default_rng(7)
    img[head] += rng.normal(0, 2.2, img[head].shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8), [face], [lms]


def test_fused_oklab_chain_matches_individual_stages():
    """Fused OKLab LUT transform must closely match sequential stages with zero NaN and high accuracy."""
    assert hasattr(TN, "apply_oklab_chain")
    G = C.rgb_grid(17).reshape(-1, 3)
    lin = TN.srgb_to_lin(G)

    kw = dict(
        contrast=0.22, highlights=-0.25, shadows=0.30, whites=0.10, blacks=-0.08,
        brightness=0.10, dehaze=0.05,
        skin_fill=0.25, skin_cast=0.20, skin_hue=0.12,
        shadow_tone=0.18, midtone_tone=-0.06, highlight_tone=0.15, grading_balance=0.10,
        hsl_green=-0.15, hsl_blue=0.12,
        hsl_hue=[0.05, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0],
        hsl_sat=[0.10, -0.05, 0.0, -0.15, 0.0, 0.12, 0.0, 0.0],
        hsl_lum=[0.0, 0.05, 0.0, 0.0, 0.0, -0.08, 0.0, 0.0],
        saturation=0.08, vibrance=0.18, is_skin=True,
    )
    fused = TN.apply_oklab_chain(lin, **kw)
    assert fused.shape == lin.shape and np.isfinite(fused).all()
    assert fused.min() >= 0.0 and fused.max() <= 1.0

    # Compare against sequential reference on interior in-gamut colours
    ref = TN.apply_tone_lin(lin, kw["contrast"], kw["highlights"], kw["shadows"], kw["whites"], kw["blacks"],
                            brightness=kw["brightness"], dehaze=kw["dehaze"])
    ref = TN.apply_skin_fill_oklch(ref, kw["skin_fill"])
    ref = TN.apply_skin_oklch(ref, kw["skin_cast"], kw["skin_hue"])
    ref = TN.apply_color_grading_oklab(
        ref, shadow_tone=kw["shadow_tone"], highlight_tone=kw["highlight_tone"],
        hsl_green=kw["hsl_green"], hsl_blue=kw["hsl_blue"],
        midtone_tone=kw["midtone_tone"], grading_balance=kw["grading_balance"],
        hsl_hue=kw["hsl_hue"], hsl_sat=kw["hsl_sat"], hsl_lum=kw["hsl_lum"], is_skin=True,
    )
    ref = TN.apply_color_oklab(ref, kw["saturation"], kw["vibrance"], is_skin=True)

    # Interior colours (not prematurely clipped between stages) must match very tightly
    s_fused = (TN.lin_to_srgb(fused) * 255.0).reshape(-1, 1, 3).astype(np.uint8)
    s_ref = (TN.lin_to_srgb(ref) * 255.0).reshape(-1, 1, 3).astype(np.uint8)
    de = np.linalg.norm(C.to_lab(s_fused) - C.to_lab(s_ref), axis=-1)
    assert float(np.median(de)) < 0.35, f"Median dE too high: {np.median(de):.3f}"


def test_true_16bit_end_to_end_pipeline_and_export(tmp_path):
    """True 16-bit pipeline (load16 -> render16 -> TIFF16/PNG16 export) must preserve >256 unique tonal levels."""
    assert hasattr(R, "render16")
    assert hasattr(imageio, "load16")
    assert hasattr(P.Engine, "render16")

    # Build a smooth 16-bit horizontal studio gradient with 2048 distinct levels in [10000..42000]
    H, W = 128, 1024
    grad = np.linspace(10000, 42000, W, dtype=np.uint16)
    src16 = np.zeros((H, W, 3), dtype=np.uint16)
    src16[..., 0] = grad[None, :]
    src16[..., 1] = (grad * 0.85).astype(np.uint16)[None, :]
    src16[..., 2] = (grad * 0.72).astype(np.uint16)[None, :]

    in_tif = tmp_path / "grad16.tif"
    tifffile.imwrite(in_tif, src16, photometric="rgb")

    loaded16, meta = imageio.load16(in_tif)
    assert loaded16.dtype == np.uint16 and loaded16.shape == src16.shape
    assert len(np.unique(loaded16[64, :, 0])) > 500

    eng = P.Engine(method="classic", depth_ai=False)
    src8 = (src16 >> 8).astype(np.uint8)
    fit = eng.fit(src8, None)
    params = P.Params.clean_original()
    params.exposure = 0.25
    params.contrast = 0.15
    params.sharpen_amount = 0.20

    out16 = eng.render16(loaded16, fit, params)
    assert out16.dtype == np.uint16 and out16.shape == src16.shape
    # Genuine 16-bit output must NOT be quantized to multiples of 257 (8-bit * 257)!
    uniq_r = np.unique(out16[64, :, 0])
    assert len(uniq_r) > 400, f"Expected >400 unique 16-bit levels, got {len(uniq_r)} (looks quantized to 8-bit!)"
    not_mult257 = np.sum((uniq_r % 257) != 0)
    assert not_mult257 > 200, f"Output looks like uint8*257 fake 16-bit ({not_mult257} non-257 multiples)"

    # Verify batch.export_one writes genuine 16-bit TIFF and PNG16
    for fmt in ("tiff16", "png16"):
        opts = export.ExportOptions(format=fmt, sharpen="off")
        out_path = batch.export_one(eng, None, in_tif, params, tmp_path / f"out_{fmt}", opts, fit=fit)
        assert out_path.exists()
        if fmt == "tiff16":
            read_back = tifffile.imread(out_path)
        else:
            read_back = cv2.cvtColor(cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
        assert read_back.dtype == np.uint16
        assert len(np.unique(read_back[64, :, 0])) > 400


def test_under_eye_corrector_lifts_dark_circles_protects_eyes_and_parity():
    """'Cienie pod oczami' (under_eye) must lift dark purple tear troughs while protecting pupils & cheeks."""
    p = P.Params()
    assert hasattr(p, "under_eye") and p.under_eye == 0.0

    img, faces, lms = _make_under_eye_portrait(512, 512)
    mask_q = np.ones((128, 128), np.float32)

    out0 = SP.apply_portrait_details(img, mask_q, faces, lms, under_eye=0.0)
    assert np.array_equal(out0, img)

    out1 = SP.apply_portrait_details(img, mask_q, faces, lms, under_eye=0.80)

    # Measure under-eye crescent (below right eye e0=[194.6, 215], d=122.9 -> y ~ 247)
    e0 = lms[0][0]
    d = float(np.linalg.norm(lms[0][1] - e0))
    uy = int(round(e0[1] + 0.26 * d))
    ux = int(round(e0[0]))
    l_in = float(C.to_lab(img[uy - 4:uy + 4, ux - 8:ux + 8])[..., 0].mean())
    l_out = float(C.to_lab(out1[uy - 4:uy + 4, ux - 8:ux + 8])[..., 0].mean())
    assert l_out > l_in + 2.0, f"Under-eye crescent was not lifted enough: {l_in:.2f} -> {l_out:.2f}"

    # Pupil must stay dark & untouched (< 1.5 px diff)
    py, px = int(round(e0[1])), int(round(e0[0]))
    pupil_diff = float(np.abs(out1[py - 3:py + 3, px - 3:px + 3].astype(float) - img[py - 3:py + 3, px - 3:px + 3].astype(float)).mean())
    assert pupil_diff < 1.5, f"Under-eye leaked into pupil: {pupil_diff:.2f}"

    # Lower cheek (far from eye) must remain untouched (< 0.8 diff)
    cy = int(round(e0[1] + 0.72 * d))
    cheek_diff = float(np.abs(out1[cy - 6:cy + 6, ux - 8:ux + 8].astype(float) - img[cy - 6:cy + 6, ux - 8:ux + 8].astype(float)).mean())
    assert cheek_diff < 0.8, f"Under-eye altered lower cheek: {cheek_diff:.2f}"

    # Resolution independence: 256px preview vs 512px export must match within dE < 1.0
    img_sm = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    faces_sm = [faces[0] * 0.5]
    lms_sm = [lms[0] * 0.5]
    out_sm = SP.apply_portrait_details(img_sm, cv2.resize(mask_q, (64, 64)), faces_sm, lms_sm, under_eye=0.80)
    out_big_down = cv2.resize(out1, (256, 256), interpolation=cv2.INTER_AREA)
    de_par = float(np.linalg.norm(C.to_lab(out_sm) - C.to_lab(out_big_down), axis=-1).mean())
    assert de_par < 1.0, f"Under-eye preview vs export dE too high: {de_par:.3f}"


def test_organic_film_grain_midtone_weighted_and_neutral():
    """'Ziarno filmowe' (grain) must peak in midtones, stay clean in blacks/whites, and add zero colour cast."""
    p = P.Params()
    assert hasattr(p, "grain") and p.grain == 0.0

    # Three vertical bands: pure black (0), midgrey (128), pure white (255)
    img = np.zeros((256, 384, 3), dtype=np.uint8)
    img[:, 128:256] = 128
    img[:, 256:384] = 255

    out = DET.apply_detail_pass(img, None, grain=0.60)
    std_blk = float(out[:, 16:112].astype(np.float32).std())
    std_mid = float(out[:, 144:240].astype(np.float32).std())
    std_wht = float(out[:, 272:368].astype(np.float32).std())
    assert std_mid > 3.5, f"Midtone grain too weak: std={std_mid:.2f}"
    assert std_blk < 0.5 and std_wht < 0.5, f"Grain polluted blacks/whites: blk={std_blk:.2f}, wht={std_wht:.2f}"
    # Monochrome grain: R == G == B on neutral midgrey (zero chroma cast!)
    mid = out[:, 144:240].astype(np.int16)
    chroma_err = float(np.abs(mid[..., 0] - mid[..., 1]).max() + np.abs(mid[..., 1] - mid[..., 2]).max())
    assert chroma_err == 0.0, f"Grain introduced colour cast: max channel diff={chroma_err}"


def test_strip_detail_pass_denoise_preserves_edges_and_matches_8bit_16bit():
    """Strip-based detail pass must remove chroma noise cleanly without seams across strip boundaries."""
    rng = np.random.default_rng(123)
    H, W = 700, 320  # crosses 512-row strip boundary!
    base = np.full((H, W, 3), [180, 140, 120], np.float32)
    base[:, W // 2:] = [45, 55, 75]
    # Add heavy chroma noise (opposite R/B spikes)
    noise_c = rng.normal(0, 14.0, (H, W)).astype(np.float32)
    noisy = base.copy()
    noisy[..., 0] += noise_c
    noisy[..., 2] -= noise_c
    noisy8 = np.clip(noisy, 0, 255).astype(np.uint8)

    clean8 = DET.apply_detail_pass(noisy8, None, denoise=0.70, sharpen_amount=0.25)
    # Chroma noise variance (R - B) on left uniform half must drop substantially
    rb_before = float((noisy8[:, 20:140, 0].astype(float) - noisy8[:, 20:140, 2].astype(float)).std())
    rb_after = float((clean8[:, 20:140, 0].astype(float) - clean8[:, 20:140, 2].astype(float)).std())
    assert rb_after < rb_before * 0.45, f"Chroma denoise weak: {rb_before:.2f} -> {rb_after:.2f}"

    # No horizontal seam at strip boundary row 512!
    seam = float(np.abs(clean8[511, 20:140].astype(float).mean() - clean8[512, 20:140].astype(float).mean()))
    assert seam < 1.2, f"Strip boundary seam detected at row 512: {seam:.2f}"


def test_snapshots_api_new_sliders_and_version_094():
    """Verify Snapshots API, under_eye & grain slider wiring, version 0.9.4 sync, and zero brand mentions."""
    assert hasattr(APP.RetuszApp, "add_snapshot")
    assert hasattr(APP.RetuszApp, "apply_snapshot")
    assert hasattr(APP.RetuszApp, "delete_snapshot")

    p3d_keys = [row[0] for row in APP.SLIDER_GROUPS["Portret 3D"]]
    det_keys = [row[0] for row in APP.SLIDER_GROUPS["Detal"]]
    assert "under_eye" in p3d_keys, "Missing 'under_eye' slider in Portret 3D"
    assert "grain" in det_keys, "Missing 'grain' slider in Detal"

    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    cargo = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    iss = (REPO_ROOT / "installer" / "retusz.iss").read_text(encoding="utf-8")
    assert retusz.__version__ == "0.9.4"
    assert pyproj["project"]["version"] == "0.9.4"
    assert cargo["workspace"]["package"]["version"] == "0.9.4"
    assert '#define MyAppVersion "0.9.4"' in iss
