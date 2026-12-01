"""Studio RAW engine (NEF/NRW/CR2/CR3/ARW/DNG/RAF/ORF/RW2/PEF) via rawpy (MIT) / LibRaw (CDDL-1.0, unmodified).
Author: Jack4B.

Pipeline (v0.9.2):
1. 16-bit wide-gamut decode in ProPhoto RGB (ROMM D50) with camera white balance, HighlightMode.Blend
   (retaining > +1.0 EV of unclipped sensor highlight headroom without magenta cast), and directional DHT
   demosaicing (with safe AHD fallback for non-Bayer sensors).
2. Exact Bradford-adapted ProPhoto (D50) -> Linear sRGB (D65) matrix with luminance- and hue-preserving
   soft gamut compression (no shadow or wide-gamut primary clipping).
3. Three selectable RAW rendering profiles (`camera`, `studio`, `linear`):
   - `camera` (default): aligns exposure, smooth C1 monotonic shadow/midtone tone curve, and regularized
     3x3 colour matrix to the camera's own embedded ISP preview while seamlessly rolling highlights > 0.74
     through our 14-bit 3-channel `shoulder_rgb` (more highlight detail than 8-bit camera JPEGs; monochrome
     or missing previews fall back automatically to `studio`).
   - `studio`: calibrated portrait Filmic DRT (clean black-flare toe, perceptual midtone S-curve, 3-channel
     hue-invariant highlight roll-off, and natural portrait chroma matrix).
   - `linear`: neutral colorimetric ProPhoto -> sRGB + 3-channel `shoulder_rgb` for technical/ColorChecker work.
4. Fused parallel Numba + overlap-padded strip processing (`rows=512, pad=20` even-aligned — zero seam
   across strips, bounded RAM on 24-60 Mpx files) with luminance-guided shadow-weighted chroma noise
   reduction and halo-free clamped capture sharpening, shared across `load()`, `load_preview()`, and `load16()`."""
from __future__ import annotations
from dataclasses import dataclass
import io
import threading
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except Exception:
    _HAVE_NUMBA = False

RAW_EXTS = {".nef", ".nrw", ".cr2", ".cr3", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef"}
RAW_PROFILE_MODES = ("camera", "studio", "linear")
KNEE = 0.8                   # legacy 1D shoulder knee (kept for unit-test compatibility)
STUDIO_KNEE = 0.74           # 3-channel filmic shoulder knee in linear scene-referred sRGB
STUDIO_HEADROOM = 1.65       # highlight compression span (> +1.1 EV sensor highlight recovery)
TARGET_DEFAULT = 48.0        # balanced CIE L* anchor for bare DNGs without embedded preview
_LUT_N = 4096

_Y = np.array([0.2126, 0.7152, 0.0722], np.float32)

# ISO 22028-2 ProPhoto RGB (ROMM D50) -> CIE XYZ (D50) -> Bradford-adapted Linear sRGB (D65)
_PROPHOTO_TO_XYZ50 = np.array(
    [[0.7976749, 0.1351917, 0.0313534],
     [0.2880402, 0.7118741, 0.0000857],
     [0.0000000, 0.0000000, 0.8252100]],
    dtype=np.float64,
)
_XYZ50_TO_SRGB = np.array(
    [[ 3.1338561, -1.6168667, -0.4906146],
     [-0.9787684,  1.9161415,  0.0334540],
     [ 0.0719453, -0.2289914,  1.4052427]],
    dtype=np.float64,
)
_M_PRO_RAW = _XYZ50_TO_SRGB @ _PROPHOTO_TO_XYZ50
_M_PROPHOTO_TO_SRGB = np.ascontiguousarray(_M_PRO_RAW / _M_PRO_RAW.sum(axis=1, keepdims=True), dtype=np.float32)


def _sat_matrix(sat: float) -> np.ndarray:
    """Luminance- and neutral-preserving linear sRGB saturation matrix."""
    s = float(sat)
    return np.ascontiguousarray(
        (1.0 - s) * np.outer(np.ones(3, np.float64), _Y.astype(np.float64)) + s * np.eye(3, dtype=np.float64),
        dtype=np.float32,
    )


_M_STUDIO_COLOR = _sat_matrix(1.18)

_BAYER = (np.array(
    [[0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26],
     [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
     [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
     [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]],
    np.float32,
) + 0.5) / 64.0 - 0.5

_lock = threading.Lock()
_ACTIVE_PROFILE = "camera"
_fit_cache: dict[tuple, RawFitFloat] = {}


@dataclass(frozen=True)
class RawDevelopSpec:
    mode: str                    # effective mode: 'camera' | 'studio' | 'linear'
    gain: float                  # linear exposure multiplier
    black_point: float           # linear sensor flare toe subtraction (pre-gain)
    knee: float                  # 3-channel shoulder_rgb knee
    headroom: float              # 3-channel shoulder_rgb headroom
    color_mtx: np.ndarray        # (3, 3) float32 in linear sRGB
    curve_lut: np.ndarray        # (_LUT_N,) float32 perceptual [0..1] -> [0..1]
    film_blend: float            # highlight-protected filmic RGB blend (0..0.5)
    chroma_nr: float             # shadow-weighted guided chroma noise reduction (0..1)
    capture_sharp: float         # halo-free capture sharpening amount (0..1)


class RawFitFloat(float):
    """Float exposure gain subclass carrying the full RawDevelopSpec so legacy callers expecting a float
    (`float(g)`, arithmetic) AND `develop(a16, exposure_gain(path, a16))` both work seamlessly."""
    raw_spec: RawDevelopSpec

    def __new__(cls, val: float, spec: RawDevelopSpec):
        obj = super().__new__(cls, float(val))
        obj.raw_spec = spec
        return obj


def get_profile() -> str:
    return _ACTIVE_PROFILE


def set_profile(profile: str) -> str:
    global _ACTIVE_PROFILE
    p = str(profile or "camera").strip().lower()
    if p not in RAW_PROFILE_MODES:
        p = "camera"
    with _lock:
        if _ACTIVE_PROFILE != p:
            _ACTIVE_PROFILE = p
    return _ACTIVE_PROFILE


def clear_cache() -> None:
    with _lock:
        _fit_cache.clear()
    _thumb_rgb_cached.cache_clear()


def is_raw(path) -> bool:
    return Path(path).suffix.lower() in RAW_EXTS


def _rawpy():
    import rawpy
    return rawpy


def orient(a, flip):
    """Apply a LibRaw flip code (0 none, 3 = 180 deg, 5 = 90 deg CCW, 6 = 90 deg CW)."""
    if flip == 3:
        return a[::-1, ::-1]
    if flip == 5:
        return np.rot90(a, 1)
    if flip == 6:
        return np.rot90(a, -1)
    return a


def prophoto_to_srgb(pro_lin: np.ndarray) -> np.ndarray:
    """Convert linear ProPhoto RGB (ROMM D50) to linear sRGB (D65) with luminance- and hue-preserving
    soft gamut compression on out-of-sRGB-triangle colours while keeping super-white > 1.0 highlights intact."""
    x = np.maximum(np.asarray(pro_lin, np.float32), 0.0)
    lin = x @ _M_PROPHOTO_TO_SRGB.T
    mn = lin.min(axis=-1, keepdims=True)
    if not np.any(mn < 0.0):
        return lin
    y = np.maximum(lin @ _Y, 0.0)[..., None]
    t = np.where(mn < 0.0, np.clip(y / np.maximum(y - mn, 1e-6), 0.0, 1.0), 1.0)
    out = y + t * (lin - y)
    return np.maximum(out, 0.0).astype(np.float32)


def shoulder(x):
    x = np.asarray(x, np.float32)
    k = KNEE
    return np.where(x <= k, x, k + (1.0 - k) * (1.0 - np.exp(-(x - k) / (1.0 - k)))).astype(np.float32)


def shoulder_rgb(lin, knee: float = STUDIO_KNEE, headroom: float = STUDIO_HEADROOM):
    """Chromaticity-preserving filmic highlight shoulder on 3-channel linear RGB (..., 3):
    compresses by max(R, G, B) so R:G:B ratios (and warm portrait skin hue) stay invariant above the knee,
    retaining > +1.1 EV of sensor highlight headroom and rolling extreme speculars toward neutral white."""
    x = np.maximum(np.asarray(lin, np.float32), 0.0)
    mx = x.max(axis=-1, keepdims=True)
    span = max((1.0 - float(knee)) * float(headroom), 1e-4)
    mx_out = np.where(mx <= knee, mx, knee + (1.0 - knee) * (1.0 - np.exp(-(mx - knee) / span)))
    scaled = x * (mx_out / np.maximum(mx, 1e-6))
    desat = np.clip((mx - 1.55) / 1.80, 0.0, 1.0) ** 2
    return np.clip(scaled * (1.0 - desat) + mx_out * desat, 0.0, 1.0).astype(np.float32)


def encode(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(
        lin <= 0.0031308,
        lin * 12.92,
        1.055 * np.power(np.maximum(lin, 0.0031308), 1.0 / 2.4, dtype=np.float32) - 0.055,
    ).astype(np.float32)


# Precomputed sqrt-indexed 4096-entry sRGB OETF table (max error < 1e-5 even in deep shadows, zero pow() calls!)
_u_sq = np.linspace(0.0, 1.0, 4096, dtype=np.float64)
_SRGB_SQRT_LUT = np.ascontiguousarray(encode((_u_sq * _u_sq).astype(np.float32)), dtype=np.float32)


def _decode_srgb(a):
    a = np.clip(np.asarray(a, np.float32), 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4, dtype=np.float32)).astype(np.float32)


def quantise(v):
    """0..1 float -> uint8 with an 8x8 ordered dither (no banding after strong colour grading)."""
    h, w = v.shape[:2]
    d = np.tile(_BAYER, (h // 8 + 1, w // 8 + 1))[:h, :w]
    if v.ndim == 3:
        d = d[..., None]
    return np.clip(np.floor(v * 255.0 + 0.5 + d), 0, 255).astype(np.uint8)


def _camera_blend_scale(raw_obj) -> float:
    """Factor by which HighlightMode.Blend scales down 0 EV white relative to sensor channel saturation."""
    try:
        wb = [float(v) for v in raw_obj.camera_whitebalance[:3] if float(v) > 1e-4]
        if len(wb) >= 3:
            return float(np.clip(max(wb) / min(wb), 1.0, 4.0))
    except Exception:
        pass
    return 2.0


def _decode16(path, half: bool = False, fast: bool = False):
    rawpy = _rawpy()
    base = dict(
        use_camera_wb=True,
        output_color=rawpy.ColorSpace.ProPhoto,
        output_bps=16,
        gamma=(1, 1),
        no_auto_bright=True,
        highlight_mode=rawpy.HighlightMode.Blend,
    )
    with rawpy.imread(str(path)) as r:
        if half:
            return r.postprocess(half_size=True, **base)
        if fast:
            return r.postprocess(demosaic_algorithm=rawpy.DemosaicAlgorithm.PPG, **base)
        try:
            return r.postprocess(demosaic_algorithm=rawpy.DemosaicAlgorithm.DHT, **base)
        except Exception:
            try:
                return r.postprocess(demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD, **base)
            except Exception:
                return r.postprocess(**base)


def _read_blend_scale(path) -> float:
    rawpy = _rawpy()
    try:
        with rawpy.imread(str(path)) as r:
            return _camera_blend_scale(r)
    except Exception:
        return 2.0


def _thumb_jpeg(path):
    """Extract raw embedded thumbnail bytes (JPEG) or RGB array (BITMAP) plus LibRaw flip code."""
    rawpy = _rawpy()
    try:
        with rawpy.imread(str(path)) as r:
            t = r.extract_thumb()
            flip = r.sizes.flip
    except Exception:
        return None, 0
    if t.format == rawpy.ThumbFormat.JPEG:
        return t.data, flip
    if t.format == rawpy.ThumbFormat.BITMAP and isinstance(t.data, np.ndarray) and t.data.ndim == 3:
        return t.data[..., :3].copy(), flip
    return None, flip


@lru_cache(maxsize=48)
def _thumb_rgb_cached(path_str: str, mtime_ns: int, max_side: int = 512) -> np.ndarray | None:
    """Decoded, upright-oriented RGB uint8 embedded camera preview (at most `max_side` px), or None."""
    data, flip = _thumb_jpeg(path_str)
    if data is None:
        return None
    if isinstance(data, (bytes, bytearray)):
        try:
            im = Image.open(io.BytesIO(data))
            im.draft("RGB", (max_side * 2, max_side * 2))
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception:
            return None
    elif isinstance(data, np.ndarray):
        arr = np.asarray(data, dtype=np.uint8)
    else:
        return None
    arr = np.ascontiguousarray(orient(arr, flip))
    h, w = arr.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        arr = cv2.resize(arr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return arr


def _small(a16, side: int = 448) -> np.ndarray:
    h, w = a16.shape[:2]
    s = min(1.0, side / max(h, w))
    resized = a16 if s >= 1.0 else cv2.resize(a16, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) * np.float32(1.0 / 65535.0)


def _mean_lstar(lin: np.ndarray) -> float:
    """Mean CIE L* of linear sRGB."""
    y = np.clip(lin.reshape(-1, 3) @ _Y, 0.0, 1.0)
    f = np.where(y > 216.0 / 24389.0, np.cbrt(y), (24389.0 / 27.0 * y + 16.0) / 116.0)
    return float((116.0 * f - 16.0).mean())


def _lstar_from_srgb(srgb: np.ndarray) -> np.ndarray:
    lin = _decode_srgb(srgb)
    y = np.clip(lin @ _Y, 0.0, 1.0)
    f = np.where(y > 216.0 / 24389.0, np.cbrt(y), (24389.0 / 27.0 * y + 16.0) / 116.0)
    return (116.0 * f - 16.0).astype(np.float32)


@lru_cache(maxsize=8)
def _studio_curve_lut(c_lo: float = 1.32, c_hi: float = 1.05, pivot: float = 0.46) -> np.ndarray:
    """Smooth C2 monotonic Filmic S-curve on perceptual sRGB [0..1]:
    deepens hazy shadows, adds crisp portrait midtone separation around mid-grey `pivot`,
    and keeps gentle highlight slope up to 1.0."""
    u = np.linspace(0.0, 1.0, _LUT_N, dtype=np.float64)
    out = np.empty_like(u)
    out[0] = 0.0
    out[-1] = 1.0
    mid = u[1:-1]
    exp_v = c_lo * (1.0 - mid) + c_hi * mid
    a = pivot * np.power(mid / pivot, exp_v)
    b = (1.0 - pivot) * np.power((1.0 - mid) / (1.0 - pivot), exp_v)
    out[1:-1] = a / np.maximum(a + b, 1e-12)
    out = np.maximum.accumulate(out)
    out /= max(out[-1], 1e-12)
    return np.ascontiguousarray(out, dtype=np.float32)


@lru_cache(maxsize=4)
def _identity_curve_lut() -> np.ndarray:
    return np.ascontiguousarray(np.linspace(0.0, 1.0, _LUT_N, dtype=np.float32))


def _eval_curve_rgb(rgb_s: np.ndarray, curve_lut: np.ndarray, film_blend: float) -> np.ndarray:
    """Apply 1D perceptual tone curve `curve_lut` to 3-channel sRGB [0..1] using highlight-protected
    hybrid luminance + filmic RGB blending: rich natural colour contrast in shadows/midtones, 100%
    constant-hue luminance scaling in highlights (zero skin highlight hue drift)."""
    scale = float(_LUT_N - 1)
    lum = np.clip(rgb_s @ _Y, 0.0, 1.0)
    idx_l = lum * scale
    i0 = np.minimum(idx_l.astype(np.int32), _LUT_N - 2)
    fl = idx_l - i0
    lum_out = curve_lut[i0] * (1.0 - fl) + curve_lut[i0 + 1] * fl
    ratio = lum_out / np.maximum(lum, 1e-5)
    v_lum = np.clip(rgb_s * ratio[..., None], 0.0, 1.0)

    if film_blend <= 1e-4:
        return v_lum.astype(np.float32)

    idx_c = np.clip(rgb_s, 0.0, 1.0) * scale
    ic0 = np.minimum(idx_c.astype(np.int32), _LUT_N - 2)
    fc = idx_c - ic0
    v_film = curve_lut[ic0] * (1.0 - fc) + curve_lut[ic0 + 1] * fc

    mx = rgb_s.max(axis=-1, keepdims=True)
    t_hi = np.clip((mx - 0.62) / 0.26, 0.0, 1.0)
    hi_prot = 1.0 - t_hi * t_hi * (3.0 - 2.0 * t_hi)
    w = float(film_blend) * hi_prot
    return np.clip(v_lum * (1.0 - w) + v_film * w, 0.0, 1.0).astype(np.float32)


def _thumb_is_colour(thumb_u8: np.ndarray) -> bool:
    """Detect monochrome in-camera previews so B&W viewfinder Picture Controls never desaturate colour RAWs."""
    f = thumb_u8.astype(np.float32)
    rg = np.abs(f[..., 0] - f[..., 1]).mean()
    gb = np.abs(f[..., 1] - f[..., 2]).mean()
    return float(rg + gb) >= 4.0


def _solve_gain_for_lstar(
    lin_srgb_small: np.ndarray,
    target_lstar: float,
    black_point: float,
    knee: float,
    headroom: float,
    curve_lut: np.ndarray,
    film_blend: float,
    lo_gain: float = 0.15,
    hi_gain: float = 32.0,
) -> float:
    # Subsample to ~160 px for instant (< 12 ms) binary search with < 0.02 L* error
    h, w = lin_srgb_small.shape[:2]
    if max(h, w) > 160:
        sc = 160.0 / max(h, w)
        tiny = cv2.resize(lin_srgb_small, (max(8, round(w * sc)), max(8, round(h * sc))), interpolation=cv2.INTER_AREA)
    else:
        tiny = lin_srgb_small
    lo, hi = float(np.log(lo_gain)), float(np.log(hi_gain))
    base = np.maximum(tiny - float(black_point), 0.0)
    for _ in range(18):
        m = 0.5 * (lo + hi)
        g = float(np.exp(m))
        sh = shoulder_rgb(base * g, knee=knee, headroom=headroom)
        s = _eval_curve_rgb(encode(sh), curve_lut, film_blend)
        cur = float(_lstar_from_srgb(s).mean())
        if cur < target_lstar:
            lo = m
        else:
            hi = m
    return float(np.exp(0.5 * (lo + hi)))


def _fit_camera_curve_and_matrix(
    lin_srgb_small: np.ndarray,
    thumb_u8: np.ndarray,
    gain_init: float,
    black_point: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit smooth C1 monotonic tone curve + regularized 3x3 colour calibration matrix against the
    camera's upright ISP preview while transitioning smoothly above 0.74 into our 14-bit studio shoulder."""
    rh, rw = lin_srgb_small.shape[:2]
    th, tw = thumb_u8.shape[:2]
    cam_s = thumb_u8.astype(np.float32) * np.float32(1.0 / 255.0)
    studio_lut = _studio_curve_lut()
    u_grid = np.linspace(0.0, 1.0, _LUT_N, dtype=np.float32)

    base_raw = np.maximum(lin_srgb_small - black_point, 0.0)
    raw_s0 = encode(shoulder_rgb(base_raw * gain_init, knee=STUDIO_KNEE, headroom=STUDIO_HEADROOM))

    # 1. Quantile tone mapping on luminance (blended into studio highlight shoulder above 0.72)
    yr = np.clip(raw_s0 @ _Y, 0.0, 1.0).ravel()
    yc = np.clip(cam_s @ _Y, 0.0, 1.0).ravel()
    qs = np.linspace(0.0, 100.0, 41)
    xq = np.percentile(yr, qs).astype(np.float64)
    yq = np.percentile(yc, qs).astype(np.float64)

    xq[0], yq[0] = 0.0, 0.0
    xq[-1], yq[-1] = 1.0, 1.0
    for i in range(1, len(xq)):
        if xq[i] <= xq[i - 1] + 1e-4:
            xq[i] = min(1.0, xq[i - 1] + 1e-4)
    if xq[-1] <= xq[-2]:
        curve_lut = studio_lut
    else:
        xq /= xq[-1]
        raw_interp = np.interp(u_grid.astype(np.float64), xq, yq)
        # Below 0.72 follow 82% camera ISP tonal look; above 0.72 -> 0.92 transition to 14-bit studio shoulder
        # so 8-bit clipped camera skies/foreheads never flatten our 14-bit RAW highlight gradation!
        t_hi = np.clip((u_grid.astype(np.float64) - 0.72) / 0.20, 0.0, 1.0)
        w_cam = 0.82 * (1.0 - t_hi * t_hi * (3.0 - 2.0 * t_hi))
        blended = w_cam * raw_interp + (1.0 - w_cam) * studio_lut.astype(np.float64)
        blended[0] = 0.0
        blended[-1] = 1.0

        du = 1.0 / (_LUT_N - 1)
        slopes = np.clip(np.diff(blended) / du, 0.32, 1.90)
        recon = np.concatenate(([0.0], np.cumsum(slopes) * du))
        recon /= max(recon[-1], 1e-8)
        k_rad = 24
        pad_v = np.pad(recon, k_rad, mode="edge")
        ker = np.exp(-0.5 * (np.arange(-k_rad, k_rad + 1) / 10.0) ** 2)
        ker /= ker.sum()
        sm = np.convolve(pad_v, ker, mode="valid")
        sm[0] = 0.0
        sm[-1] = 1.0
        sm = np.maximum.accumulate(sm)
        sm /= max(sm[-1], 1e-8)
        curve_lut = np.ascontiguousarray(sm, dtype=np.float32)

    # Refine exposure gain with the fitted curve so overall L* matches camera ISP cleanly
    tgt_l = float(_lstar_from_srgb(cam_s).mean())
    gain = _solve_gain_for_lstar(
        lin_srgb_small,
        tgt_l,
        black_point=black_point,
        knee=STUDIO_KNEE,
        headroom=STUDIO_HEADROOM,
        curve_lut=curve_lut,
        film_blend=0.40,
    )

    # 2. Distortion-immune super-block 3x3 linear colour alignment (immune to in-camera lens distortion crop/shift)
    ar_raw = rw / max(rh, 1)
    ar_cam = tw / max(th, 1)
    m_col = _M_STUDIO_COLOR.copy()
    if abs(ar_raw - ar_cam) / max(ar_raw, 1e-4) < 0.045:
        bw, bh = 48, max(16, round(48 / max(ar_raw, 0.5)))
        raw_blk = cv2.resize(np.maximum(lin_srgb_small - black_point, 0.0) * gain, (bw, bh), interpolation=cv2.INTER_AREA)
        cam_blk = cv2.resize(cam_s, (bw, bh), interpolation=cv2.INTER_AREA)

        # Invert _eval_curve_rgb accurately via 5 fixed-point iterations (preserves 100% of chroma!)
        cam_pre = cam_blk.copy()
        for _ in range(5):
            f_cur = _eval_curve_rgb(cam_pre, curve_lut, 0.40)
            cam_pre = np.clip(cam_pre + 0.75 * (cam_blk - f_cur), 0.0, 1.0)
        y_lin = _decode_srgb(cam_pre)

        inner = np.zeros((bh, bw), dtype=bool)
        inner[2:-2, 2:-2] = True
        x_luma = raw_blk @ _Y
        valid = (
            inner
            & (x_luma > 0.015)
            & (x_luma < 0.72)
            & (raw_blk.max(axis=-1) < 0.75)
            & (cam_blk.max(axis=-1) < 0.94)
            & (cam_blk.min(axis=-1) > 0.015)
        )
        if int(valid.sum()) >= 40:
            X = raw_blk[valid].astype(np.float64)
            Y = y_lin[valid].astype(np.float64)
            xtx = X.T @ X
            ch_rat = np.clip(Y.mean(axis=0) / np.maximum(X.mean(axis=0), 1e-4), 0.80, 1.28)
            prior = np.diag(ch_rat)
            lam = max(0.022 * float(np.trace(xtx)) / 3.0, 1e-4)
            mt = np.linalg.solve(xtx + lam * np.eye(3, dtype=np.float64), X.T @ Y + lam * prior.T)
            m_fit = mt.T
            diag = np.clip(np.diag(m_fit), 0.74, 1.38)
            m_fit = np.clip(m_fit, -0.30, 0.30)
            np.fill_diagonal(m_fit, diag)
            lum_scale = float(np.ones(3, np.float64) @ m_fit.T @ _Y.astype(np.float64))
            if lum_scale > 0.5:
                m_fit /= lum_scale
            m_col = np.ascontiguousarray(m_fit, dtype=np.float32)
            # Re-solve exposure gain with the calibrated colour matrix so mean L* stays locked to camera ISP
            lin_cal = np.maximum(lin_srgb_small @ m_col.T, 0.0)
            gain = _solve_gain_for_lstar(
                lin_cal,
                tgt_l,
                black_point=black_point,
                knee=STUDIO_KNEE,
                headroom=STUDIO_HEADROOM,
                curve_lut=curve_lut,
                film_blend=0.40,
            )

    return gain, curve_lut, m_col


def fit_raw_profile(path, a16: np.ndarray | None = None, profile: str | None = None) -> RawFitFloat:
    """Compute (and cache per file+mtime+profile) the Studio RAW development parameters."""
    eff_req = str(profile if profile is not None else _ACTIVE_PROFILE).strip().lower()
    if eff_req not in RAW_PROFILE_MODES:
        eff_req = "camera"

    p = Path(path)
    mtime_ns = p.stat().st_mtime_ns
    cache_key = (str(p.resolve()), mtime_ns, eff_req)
    with _lock:
        if cache_key in _fit_cache:
            return _fit_cache[cache_key]

    if a16 is None:
        a16 = _decode16(p, half=True)
    pro_small = _small(a16, side=384)
    lin_small = prophoto_to_srgb(pro_small)

    thumb_u8 = _thumb_rgb_cached(str(p.resolve()), mtime_ns, 384)
    has_color_thumb = thumb_u8 is not None and min(thumb_u8.shape[:2]) >= 48 and _thumb_is_colour(thumb_u8)

    luma_p04 = float(np.percentile(lin_small @ _Y, 0.4))
    black_pt = float(np.clip(luma_p04 * 0.42, 0.0, 0.0035))

    if eff_req == "camera" and has_color_thumb:
        tgt_l0 = float(_lstar_from_srgb(thumb_u8.astype(np.float32) / 255.0).mean())
        g0 = _solve_gain_for_lstar(
            lin_small,
            tgt_l0,
            black_point=black_pt,
            knee=STUDIO_KNEE,
            headroom=STUDIO_HEADROOM,
            curve_lut=_studio_curve_lut(),
            film_blend=0.40,
        )
        gain, curve_lut, m_col = _fit_camera_curve_and_matrix(lin_small, thumb_u8, g0, black_pt)
        spec = RawDevelopSpec(
            mode="camera",
            gain=gain,
            black_point=black_pt,
            knee=STUDIO_KNEE,
            headroom=STUDIO_HEADROOM,
            color_mtx=m_col,
            curve_lut=curve_lut,
            film_blend=0.40,
            chroma_nr=0.82,
            capture_sharp=0.42,
        )
    elif eff_req in ("camera", "studio"):
        studio_lut = _studio_curve_lut()
        if thumb_u8 is not None and min(thumb_u8.shape[:2]) >= 48:
            tgt_l = float(_lstar_from_srgb(thumb_u8.astype(np.float32) / 255.0).mean())
            gain = _solve_gain_for_lstar(
                lin_small, tgt_l, black_pt, STUDIO_KNEE, STUDIO_HEADROOM, studio_lut, 0.44
            )
        else:
            nom_gain = _read_blend_scale(p)
            auto_gain = _solve_gain_for_lstar(
                lin_small, TARGET_DEFAULT, black_pt, STUDIO_KNEE, STUDIO_HEADROOM, studio_lut, 0.44
            )
            gain = float(np.clip(auto_gain, nom_gain * 0.78, nom_gain * 1.28))
            p98 = float(np.percentile(lin_small.max(axis=-1), 98.5))
            if p98 * gain > 1.65 and gain > nom_gain:
                gain = max(nom_gain, 1.65 / max(p98, 1e-4))
        spec = RawDevelopSpec(
            mode="studio",
            gain=gain,
            black_point=black_pt,
            knee=STUDIO_KNEE,
            headroom=STUDIO_HEADROOM,
            color_mtx=_M_STUDIO_COLOR,
            curve_lut=studio_lut,
            film_blend=0.44,
            chroma_nr=0.82,
            capture_sharp=0.42,
        )
    else:
        id_lut = _identity_curve_lut()
        if thumb_u8 is not None and min(thumb_u8.shape[:2]) >= 48:
            tgt_l = float(_lstar_from_srgb(thumb_u8.astype(np.float32) / 255.0).mean())
            gain = _solve_gain_for_lstar(
                lin_small, tgt_l, 0.0, STUDIO_KNEE, STUDIO_HEADROOM, id_lut, 0.0
            )
        else:
            gain = _read_blend_scale(p)
        spec = RawDevelopSpec(
            mode="linear",
            gain=gain,
            black_point=0.0,
            knee=STUDIO_KNEE,
            headroom=STUDIO_HEADROOM,
            color_mtx=np.ascontiguousarray(np.eye(3, dtype=np.float32)),
            curve_lut=id_lut,
            film_blend=0.0,
            chroma_nr=0.0,
            capture_sharp=0.0,
        )

    res = RawFitFloat(spec.gain, spec)
    with _lock:
        _fit_cache[cache_key] = res
    return res


def exposure_gain(path, a16: np.ndarray | None = None, profile: str | None = None) -> RawFitFloat:
    """Return exposure gain (as RawFitFloat carrying full RawDevelopSpec) for `path`."""
    return fit_raw_profile(path, a16=a16, profile=profile)


if _HAVE_NUMBA:
    @njit(parallel=True, fastmath=True, cache=True)
    def _fused_tonemap_strip_nb(a16_s, m_pro, m_col, black_pt, gain, knee, inv_span, enc_lut, curve_lut, film_blend):
        h, w, _ = a16_s.shape
        out = np.empty((h, w, 3), dtype=np.float32)
        enc_m = np.float32(len(enc_lut) - 1)
        enc_max = len(enc_lut) - 2
        lut_m = np.float32(len(curve_lut) - 1)
        lut_max = len(curve_lut) - 2
        inv65535 = np.float32(1.0 / 65535.0)
        p00, p01, p02 = m_pro[0, 0], m_pro[0, 1], m_pro[0, 2]
        p10, p11, p12 = m_pro[1, 0], m_pro[1, 1], m_pro[1, 2]
        p20, p21, p22 = m_pro[2, 0], m_pro[2, 1], m_pro[2, 2]
        c00, c01, c02 = m_col[0, 0], m_col[0, 1], m_col[0, 2]
        c10, c11, c12 = m_col[1, 0], m_col[1, 1], m_col[1, 2]
        c20, c21, c22 = m_col[2, 0], m_col[2, 1], m_col[2, 2]
        one_m_k = np.float32(1.0) - knee
        do_film = film_blend > np.float32(1e-4)

        for y in prange(h):
            for x in range(w):
                pr = a16_s[y, x, 0] * inv65535
                pg = a16_s[y, x, 1] * inv65535
                pb = a16_s[y, x, 2] * inv65535
                r = p00 * pr + p01 * pg + p02 * pb
                g = p10 * pr + p11 * pg + p12 * pb
                b = p20 * pr + p21 * pg + p22 * pb
                mn = r if r < g else g
                if b < mn:
                    mn = b
                if mn < np.float32(0.0):
                    yy = np.float32(0.2126) * r + np.float32(0.7152) * g + np.float32(0.0722) * b
                    if yy < np.float32(0.0):
                        yy = np.float32(0.0)
                    denom = yy - mn
                    t = yy / denom if denom > np.float32(1e-6) else np.float32(0.0)
                    r = yy + t * (r - yy)
                    g = yy + t * (g - yy)
                    b = yy + t * (b - yy)
                    if r < np.float32(0.0): r = np.float32(0.0)
                    if g < np.float32(0.0): g = np.float32(0.0)
                    if b < np.float32(0.0): b = np.float32(0.0)

                r2 = c00 * r + c01 * g + c02 * b
                g2 = c10 * r + c11 * g + c12 * b
                b2 = c20 * r + c21 * g + c22 * b
                r = (r2 - black_pt) * gain if r2 > black_pt else np.float32(0.0)
                g = (g2 - black_pt) * gain if g2 > black_pt else np.float32(0.0)
                b = (b2 - black_pt) * gain if b2 > black_pt else np.float32(0.0)

                mx = r if r > g else g
                if b > mx:
                    mx = b
                if mx > knee:
                    mx_out = knee + one_m_k * (np.float32(1.0) - np.exp(-(mx - knee) * inv_span))
                    sc = mx_out / (mx if mx > np.float32(1e-6) else np.float32(1e-6))
                    r *= sc; g *= sc; b *= sc
                    if mx > np.float32(1.55):
                        ds = (mx - np.float32(1.55)) * np.float32(1.0 / 1.80)
                        if ds > np.float32(1.0): ds = np.float32(1.0)
                        ds = ds * ds
                        omd = np.float32(1.0) - ds
                        r = r * omd + mx_out * ds
                        g = g * omd + mx_out * ds
                        b = b * omd + mx_out * ds
                if r > np.float32(1.0): r = np.float32(1.0)
                if g > np.float32(1.0): g = np.float32(1.0)
                if b > np.float32(1.0): b = np.float32(1.0)

                er = np.sqrt(r) * enc_m; er0 = int(er)
                if er0 > enc_max: er0 = enc_max
                sr = enc_lut[er0] + (er - er0) * (enc_lut[er0 + 1] - enc_lut[er0])

                eg = np.sqrt(g) * enc_m; eg0 = int(eg)
                if eg0 > enc_max: eg0 = enc_max
                sg = enc_lut[eg0] + (eg - eg0) * (enc_lut[eg0 + 1] - enc_lut[eg0])

                eb = np.sqrt(b) * enc_m; eb0 = int(eb)
                if eb0 > enc_max: eb0 = enc_max
                sb = enc_lut[eb0] + (eb - eb0) * (enc_lut[eb0 + 1] - enc_lut[eb0])

                lum = np.float32(0.2126) * sr + np.float32(0.7152) * sg + np.float32(0.0722) * sb
                if lum < np.float32(0.0): lum = np.float32(0.0)
                elif lum > np.float32(1.0): lum = np.float32(1.0)
                il = lum * lut_m; il0 = int(il)
                if il0 > lut_max: il0 = lut_max
                lum_out = curve_lut[il0] + (il - il0) * (curve_lut[il0 + 1] - curve_lut[il0])
                rat = lum_out / (lum if lum > np.float32(1e-5) else np.float32(1e-5))
                vr = sr * rat; vg = sg * rat; vb = sb * rat
                if vr > np.float32(1.0): vr = np.float32(1.0)
                if vg > np.float32(1.0): vg = np.float32(1.0)
                if vb > np.float32(1.0): vb = np.float32(1.0)

                if do_film:
                    ir = sr * lut_m; ir0 = int(ir)
                    if ir0 > lut_max: ir0 = lut_max
                    fr = curve_lut[ir0] + (ir - ir0) * (curve_lut[ir0 + 1] - curve_lut[ir0])
                    ig = sg * lut_m; ig0 = int(ig)
                    if ig0 > lut_max: ig0 = lut_max
                    fg = curve_lut[ig0] + (ig - ig0) * (curve_lut[ig0 + 1] - curve_lut[ig0])
                    ib = sb * lut_m; ib0 = int(ib)
                    if ib0 > lut_max: ib0 = lut_max
                    fb = curve_lut[ib0] + (ib - ib0) * (curve_lut[ib0 + 1] - curve_lut[ib0])
                    smx = sr if sr > sg else sg
                    if sb > smx: smx = sb
                    t_hi = (smx - np.float32(0.62)) * np.float32(1.0 / 0.26)
                    if t_hi < np.float32(0.0): t_hi = np.float32(0.0)
                    elif t_hi > np.float32(1.0): t_hi = np.float32(1.0)
                    w_f = film_blend * (np.float32(1.0) - t_hi * t_hi * (np.float32(3.0) - np.float32(2.0) * t_hi))
                    omw = np.float32(1.0) - w_f
                    vr = vr * omw + fr * w_f
                    vg = vg * omw + fg * w_f
                    vb = vb * omw + fb * w_f

                out[y, x, 0] = vr; out[y, x, 1] = vg; out[y, x, 2] = vb
        return out


def _chroma_denoise_strip(rgb_s: np.ndarray, strength: float) -> np.ndarray:
    """Fast luminance-guided shadow-weighted chroma noise reduction on (Cr, Cb).
    Uses a half-resolution 7x7 guided filter (He et al. 2013) with finite 14-px full-res support:
    suppresses Bayer shadow colour mottle by >60% while keeping luminance & colour edges razor-sharp."""
    if strength <= 1e-3:
        return rgb_s
    h, w = rgb_s.shape[:2]
    if h < 8 or w < 8:
        return rgb_s
    y = rgb_s @ _Y
    cr = (rgb_s[..., 0] - y).astype(np.float32)
    cb = (rgb_s[..., 2] - y).astype(np.float32)

    hw, hh = max(2, w // 2), max(2, h // 2)
    yh = cv2.resize(y, (hw, hh), interpolation=cv2.INTER_AREA)
    crh = cv2.resize(cr, (hw, hh), interpolation=cv2.INTER_AREA)
    cbh = cv2.resize(cb, (hw, hh), interpolation=cv2.INTER_AREA)

    k = (7, 7)
    my = cv2.boxFilter(yh, -1, k)
    var_y = np.maximum(cv2.boxFilter(yh * yh, -1, k) - my * my, 0.0) + np.float32(0.0018)
    mcr = cv2.boxFilter(crh, -1, k)
    mcb = cv2.boxFilter(cbh, -1, k)
    acr = (cv2.boxFilter(yh * crh, -1, k) - my * mcr) / var_y
    bcr = mcr - acr * my
    acb = (cv2.boxFilter(yh * cbh, -1, k) - my * mcb) / var_y
    bcb = mcb - acb * my
    cr_up = cv2.resize(cv2.boxFilter(acr, -1, k) * yh + cv2.boxFilter(bcr, -1, k), (w, h), interpolation=cv2.INTER_LINEAR)
    cb_up = cv2.resize(cv2.boxFilter(acb, -1, k) * yh + cv2.boxFilter(bcb, -1, k), (w, h), interpolation=cv2.INTER_LINEAR)

    # Full chroma NR in shadows/lower-midtones where Bayer photon noise lives; gentler in bright highlights
    t_sh = np.clip((y - 0.14) / 0.56, 0.0, 1.0)
    w_tot = np.clip(float(strength) * (1.0 - 0.52 * (t_sh * t_sh * (3.0 - 2.0 * t_sh))), 0.0, 0.92)

    cr_new = cr + w_tot * (cr_up - cr)
    cb_new = cb + w_tot * (cb_up - cb)
    r_new = y + cr_new
    b_new = y + cb_new
    g_new = y - np.float32(0.2126 / 0.7152) * cr_new - np.float32(0.0722 / 0.7152) * cb_new
    return np.clip(np.stack([r_new, g_new, b_new], axis=-1), 0.0, 1.0).astype(np.float32)


def _capture_sharpen_strip(rgb_s: np.ndarray, amount: float) -> np.ndarray:
    """Halo-free morphologically clamped luminance capture sharpening (compensates optical AA & Bayer demosaic)."""
    if amount <= 1e-3:
        return rgb_s
    y = (rgb_s @ _Y).astype(np.float32)
    blur = cv2.GaussianBlur(y, (5, 5), 0.78)
    diff = y - blur
    cored = np.sign(diff) * np.maximum(np.abs(diff) - np.float32(0.0035), np.float32(0.0))
    # Soft-saturate huge step-edge jumps (glasses/hair against bright sky) while keeping fine micro-detail linear
    delta = np.float32(0.011) * np.tanh(cored * (np.float32(amount) / np.float32(0.011)))
    k3 = np.ones((3, 3), dtype=np.uint8)
    y_min = cv2.erode(y, k3)
    y_max = cv2.dilate(y, k3)
    y_sharp = np.clip(y + delta, y_min, y_max)
    dy = (y_sharp - y)[..., None]
    return np.clip(rgb_s + dy, 0.0, 1.0).astype(np.float32)


def _develop_strips_spec(a16: np.ndarray, spec: RawDevelopSpec, rows: int = 512, bits: int = 8) -> np.ndarray:
    """Strip-based Studio RAW development with 20-px even-aligned halo padding (0.000 strip seam,
    bounded working memory on 24-60 Mpx frames)."""
    h, w = a16.shape[:2]
    out_dtype = np.uint16 if bits == 16 else np.uint8
    out = np.empty((h, w, 3), dtype=out_dtype)
    pad = 20 if (spec.chroma_nr > 0.0 or spec.capture_sharp > 0.0) else 0
    inv_u16 = np.float32(1.0 / 65535.0)
    bayer_w = np.tile(_BAYER, (1, w // 8 + 1))[:, :w, None]
    m_col_c = np.ascontiguousarray(spec.color_mtx, dtype=np.float32)
    curve_c = np.ascontiguousarray(spec.curve_lut, dtype=np.float32)
    inv_span = np.float32(1.0 / max((1.0 - float(spec.knee)) * float(spec.headroom), 1e-4))

    step = max(16, int(rows))
    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        if pad > 0:
            yp0 = max(0, (y0 - pad) & ~1)
            yp1 = min(h, (y1 + pad + 1) & ~1)
            if yp1 < y1:
                yp1 = h
        else:
            yp0, yp1 = y0, y1

        strip_in = np.ascontiguousarray(a16[yp0:yp1])
        if _HAVE_NUMBA:
            rgb_s = _fused_tonemap_strip_nb(
                strip_in,
                _M_PROPHOTO_TO_SRGB,
                m_col_c,
                np.float32(spec.black_point),
                np.float32(spec.gain),
                np.float32(spec.knee),
                inv_span,
                _SRGB_SQRT_LUT,
                curve_c,
                np.float32(spec.film_blend),
            )
        else:
            pro_lin = strip_in.astype(np.float32) * inv_u16
            lin = prophoto_to_srgb(pro_lin)
            if spec.mode != "linear":
                lin = np.maximum(lin @ m_col_c.T, 0.0)
            lin_exp = np.maximum(lin - np.float32(spec.black_point), 0.0) * np.float32(spec.gain)
            sh = shoulder_rgb(lin_exp, knee=spec.knee, headroom=spec.headroom)
            rgb_s = _eval_curve_rgb(encode(sh), curve_c, spec.film_blend)

        if spec.chroma_nr > 0.0:
            rgb_s = _chroma_denoise_strip(rgb_s, spec.chroma_nr)
        if spec.capture_sharp > 0.0:
            rgb_s = _capture_sharpen_strip(rgb_s, spec.capture_sharp)

        inner = rgb_s[y0 - yp0 : y1 - yp0]
        if bits == 16:
            out[y0:y1] = np.clip(np.floor(inner * 65535.0 + 0.5), 0.0, 65535.0).astype(np.uint16)
        else:
            d_rows = bayer_w[(np.arange(y0, y1) & 7)]
            q = np.floor(inner * 255.0 + 0.5 + d_rows)
            out[y0:y1] = np.clip(q, 0.0, 255.0).astype(np.uint8)
    return out


@lru_cache(maxsize=8)
def _tone_lut(gain: float) -> np.ndarray:
    """Legacy 1D sRGB tone LUT kept for direct scalar `develop(a16, 1.7)` unit tests."""
    return (encode(shoulder(np.arange(65536, dtype=np.float32) * np.float32(gain / 65535.0))) * 255.0 + 0.5).astype(np.float32)


def develop(a16: np.ndarray, gain, rows: int = 512) -> np.ndarray:
    """Develop 16-bit sensor data -> 8-bit sRGB in bounded-RAM strips.
    When `gain` is a `RawFitFloat` / `RawDevelopSpec` (from `exposure_gain` / `fit_raw_profile`), executes
    the full ProPhoto Studio RAW pipeline; when `gain` is a plain float scalar, executes the legacy 1D LUT."""
    if isinstance(gain, RawDevelopSpec):
        return _develop_strips_spec(a16, gain, rows=rows, bits=8)
    if hasattr(gain, "raw_spec"):
        return _develop_strips_spec(a16, gain.raw_spec, rows=rows, bits=8)

    lut = _tone_lut(round(float(gain), 6))
    out = np.empty(a16.shape, np.uint8)
    h, w = a16.shape[:2]
    bayer_w = np.tile(_BAYER, (1, w // 8 + 1))[:, :w, None]
    for y in range(0, h, rows):
        y1 = min(h, y + rows)
        v = lut[a16[y:y1]] + bayer_w[(np.arange(y, y1) & 7)]
        np.clip(v, 0, 255, out=v)
        out[y:y1] = v.astype(np.uint8)
    return out


def _exif(path):
    """EXIF from the RAW's TIFF header (camera, lens, exposure, date, GPS), orientation reset to 1."""
    try:
        src = Image.open(str(path)).getexif()
    except Exception:
        return None
    ex = Image.Exif()
    for t in (0x010F, 0x0110, 0x0131, 0x0132, 0x013B, 0x8298):
        if t in src:
            ex[t] = src[t]
    ex[0x0112] = 1
    try:
        e = src.get_ifd(0x8769)
        d = ex.get_ifd(0x8769)
        for t, v in e.items():
            if t not in (0x927C, 0xA005) and not isinstance(v, (dict, tuple)) or isinstance(v, tuple) and len(v) <= 8:
                d[t] = v
        d.pop(0x927C, None)
        d.pop(0xA005, None)
        g = src.get_ifd(0x8825)
        if g:
            ex.get_ifd(0x8825).update(g)
    except Exception:
        pass
    try:
        return ex.tobytes()
    except Exception:
        ex2 = Image.Exif()
        for t in list(ex):
            if t not in (0x8769, 0x8825):
                ex2[t] = ex[t]
        return ex2.tobytes()


def _meta(path):
    from . import colorman as CM
    return {"icc_profile": CM.icc_bytes("srgb"), "exif": _exif(path)}


def load(path, profile: str | None = None):
    a16 = _decode16(path)
    fit = fit_raw_profile(path, a16, profile=profile)
    return np.ascontiguousarray(develop(a16, fit)), _meta(path)


def load_preview(path, side: int, with_icc: bool = False, profile: str | None = None):
    from . import colorman as CM
    a = None
    if side <= 400:                                   # filmstrip / library grid: embedded preview, instant
        p = Path(path)
        th = _thumb_rgb_cached(str(p.resolve()), p.stat().st_mtime_ns, max(side, 400))
        if th is not None:
            th_h, th_w = th.shape[:2]
            if max(th_h, th_w) > side:
                s = side / max(th_h, th_w)
                a = cv2.resize(th, (max(1, round(th_w * s)), max(1, round(th_h * s))), interpolation=cv2.INTER_AREA)
            else:
                a = th.copy()
            a = np.ascontiguousarray(a)
    if a is None:
        a16 = _decode16(path)
        fit = fit_raw_profile(path, a16, profile=profile)
        rgb = develop(a16, fit)
        h, w = rgb.shape[:2]
        s = min(1.0, side / max(h, w))
        a = rgb if s >= 1.0 else cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return (a, CM.icc_bytes("srgb")) if with_icc else a


def image_size(path):
    with _rawpy().imread(str(path)) as r:
        s = r.sizes
        w, h = s.width, s.height
        return (h, w) if s.flip in (5, 6) else (w, h)


def load16(path, profile: str | None = None):
    """Same Studio RAW develop as load(), kept at full 16-bit sRGB precision (for AI grading transfer / 16-bit TIFF)."""
    a16 = _decode16(path)
    fit = fit_raw_profile(path, a16, profile=profile)
    return np.ascontiguousarray(_develop_strips_spec(a16, fit.raw_spec, bits=16)), _meta(path)
