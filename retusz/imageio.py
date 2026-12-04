"""JPEG/PNG/TIFF input; JPG output (quality 95 by default) keeping EXIF and the ICC profile."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from . import rawio

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"} | rawio.RAW_EXTS
JPEG_EXTS = {".jpg", ".jpeg"}
ORIENTATION = 0x0112

def list_images(folder) -> list[Path]:
    """Photos in a folder. RAW+JPEG pairs (same name) are listed once, as the RAW (the JPG export would
    otherwise overwrite one with the other)."""
    folder = Path(folder)
    ps = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith(".")]
    raw_stems = {p.stem.lower() for p in ps if rawio.is_raw(p)}
    ps = [p for p in ps if not (p.suffix.lower() in JPEG_EXTS and p.stem.lower() in raw_stems)]
    return sorted(ps, key=lambda p: p.name.lower())

def raw_twins(folder) -> int:
    """How many JPGs were hidden by list_images because a RAW with the same name exists."""
    folder = Path(folder); ps = [p for p in folder.iterdir() if p.is_file()]
    raw_stems = {p.stem.lower() for p in ps if rawio.is_raw(p)}
    return sum(1 for p in ps if p.suffix.lower() in JPEG_EXTS and p.stem.lower() in raw_stems)

def load(path):
    """Returns (rgb uint8 HxWx3, meta) with EXIF orientation applied; meta keeps icc + exif bytes."""
    if rawio.is_raw(path): return rawio.load(path)
    im = Image.open(path); im.load()
    icc = im.info.get("icc_profile"); exif_raw = im.info.get("exif")
    exif = im.getexif(); orient = exif.get(ORIENTATION, 1)
    if orient not in (0, 1):
        im = ImageOps.exif_transpose(im)
        exif[ORIENTATION] = 1; exif_raw = exif.tobytes()
    rgb = np.asarray(im.convert("RGB"))
    return np.ascontiguousarray(rgb), {"icc_profile": icc, "exif": exif_raw}

def load16(path):
    """Returns true 16-bit (rgb uint16 HxWx3, meta) with EXIF orientation applied for 16-bit TIFF/PNG export.
    Reads native 16-bit from RAW (rawio.load16), 16-bit TIFF (tifffile), or 16-bit PNG (OpenCV),
    and cleanly promotes 8-bit inputs when needed."""
    path = Path(path)
    if rawio.is_raw(path):
        return rawio.load16(path)
    suf = path.suffix.lower()
    icc = None; exif_raw = None; orient = 1
    try:
        with Image.open(path) as im:
            icc = im.info.get("icc_profile")
            exif_raw = im.info.get("exif")
            exif = im.getexif()
            orient = exif.get(ORIENTATION, 1)
            if orient not in (0, 1):
                exif[ORIENTATION] = 1
                exif_raw = exif.tobytes()
    except Exception:
        pass
    arr = None
    if suf in (".tif", ".tiff"):
        try:
            import tifffile
            raw_t = tifffile.imread(path)
            if raw_t.dtype == np.uint16:
                if raw_t.ndim == 2:
                    arr = np.repeat(raw_t[..., None], 3, axis=2)
                elif raw_t.ndim == 3 and raw_t.shape[2] >= 3:
                    arr = raw_t[..., :3]
        except Exception:
            arr = None
    elif suf == ".png":
        try:
            import cv2
            raw_p = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw_p is not None and raw_p.dtype == np.uint16:
                if raw_p.ndim == 2:
                    arr = np.repeat(raw_p[..., None], 3, axis=2)
                elif raw_p.ndim == 3 and raw_p.shape[2] >= 3:
                    arr = cv2.cvtColor(raw_p[..., :3], cv2.COLOR_BGR2RGB)
        except Exception:
            arr = None
    if arr is not None:
        if orient == 2: arr = np.fliplr(arr)
        elif orient == 3: arr = np.rot90(arr, 2)
        elif orient == 4: arr = np.flipud(arr)
        elif orient == 5: arr = np.rot90(np.fliplr(arr), 1)
        elif orient == 6: arr = np.rot90(arr, 3)
        elif orient == 7: arr = np.rot90(np.fliplr(arr), 3)
        elif orient == 8: arr = np.rot90(arr, 1)
        return np.ascontiguousarray(arr, np.uint16), {"icc_profile": icc, "exif": exif_raw}
    rgb8, meta = load(path)
    return np.ascontiguousarray(rgb8.astype(np.uint16) * 257), meta

def load_preview(path, side, with_icc=False):
    """Fast downscaled load (JPEG draft mode) for thumbnails and previews."""
    if rawio.is_raw(path): return rawio.load_preview(path, side, with_icc)
    im = Image.open(path); icc = im.info.get("icc_profile")
    try: im.draft("RGB", (side*2, side*2))   # DCT scaling only down to >= 2x the target, then a real filter
    except Exception: pass
    im = ImageOps.exif_transpose(im).convert("RGB"); im.thumbnail((side, side), Image.LANCZOS)
    a = np.asarray(im)
    return (a, icc) if with_icc else a

def image_size(path):
    if rawio.is_raw(path): return rawio.image_size(path)
    with Image.open(path) as im:
        w, h = im.size
        return (h, w) if im.getexif().get(ORIENTATION, 1) in (5, 6, 7, 8) else (w, h)

def save_jpg(path, rgb, meta=None, quality=95):
    meta = meta or {}; path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(quality=int(quality), subsampling=0, optimize=False)
    if meta.get("exif"): kw["exif"] = meta["exif"]
    if meta.get("icc_profile"): kw["icc_profile"] = meta["icc_profile"]
    tmp = path.with_suffix(path.suffix + ".tmp")
    Image.fromarray(rgb).save(tmp, "JPEG", **kw)
    tmp.replace(path)
    return path
