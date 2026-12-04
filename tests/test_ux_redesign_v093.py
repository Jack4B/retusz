"""TDD test suite for Retusz v0.9.3 — Fullscreen startup, Library catalog discovery before opening photos,
Code Review fixes (sidecar per-photo isolation, live thumb updates, open_path library refresh), and UX/UI Redesign.

Author: Jack4B.
"""
from __future__ import annotations
from pathlib import Path
import tomllib
import numpy as np
from PIL import Image

import retusz
from retusz import settings as S
from retusz.sidecar import Series
from retusz.engine.pipeline import Params
from retusz.gui import app as APP, library as LIB, dialogs as DLG


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_img(path: Path, color=(140, 120, 110)) -> Path:
    arr = np.full((64, 80, 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path, quality=90)
    return path


def test_settings_window_mode_and_recent_folders_persistence(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "data_dir", lambda: tmp_path)
    assert hasattr(S, "WINDOW_MODES")
    for mode in ("maximized", "fullscreen", "windowed"):
        assert mode in S.WINDOW_MODES

    st = S.Settings()
    assert st.window_mode == "maximized"
    assert isinstance(st.recent_folders, list)

    d1 = tmp_path / "Sesja_Slubna"; d1.mkdir()
    d2 = tmp_path / "Portret_Studio"; d2.mkdir()
    st.add_recent_folder(d1)
    st.add_recent_folder(d2)
    st.add_recent_folder(d1)  # re-adding moves d1 to top without duplicates
    assert st.recent_folders[0] == str(d1.resolve())
    assert st.recent_folders[1] == str(d2.resolve())
    assert len(st.recent_folders) == 2

    st.window_mode = "fullscreen"
    st.save()
    loaded = S.Settings.load()
    assert loaded.window_mode == "fullscreen"
    assert loaded.recent_folders == [str(d1.resolve()), str(d2.resolve())]


def test_sidecar_per_photo_only_strips_flag_heal_and_mask_strokes(tmp_path):
    """Code review bugfix: local heal_strokes, mask_strokes, and flag must never leak to series defaults."""
    ph1 = _make_img(tmp_path / "p1.jpg")
    ph2 = _make_img(tmp_path / "p2.jpg")
    ser = Series(tmp_path)
    ser.params = Params(
        exposure=0.35,
        flag=1,
        rating=5,
        strokes=[{"mode": "dodge", "points": [[0.5, 0.5]]}],
        heal_strokes=[{"size": 0.03, "points": [[0.4, 0.4]]}],
        mask_strokes=[{"mode": "sub", "size": 0.05, "points": [[0.2, 0.2]]}],
    )
    ser.save()

    reloaded = Series(tmp_path)
    assert abs(reloaded.params.exposure - 0.35) < 1e-4
    assert reloaded.params.flag == 0
    assert reloaded.params.rating == 0
    assert reloaded.params.strokes == []
    assert reloaded.params.heal_strokes == []
    assert reloaded.params.mask_strokes == []

    # sync_fields must also refuse to overwrite per-photo flag / heal / mask strokes on series defaults
    reloaded.set_override(ph1, Params(exposure=0.1, flag=-1, heal_strokes=[{"size": 0.02, "points": [[0.1, 0.1]]}]))
    reloaded.sync_fields([ph1, ph2], {"temp": 0.2, "flag": 1, "heal_strokes": [], "mask_strokes": []})
    assert abs(reloaded.params.temp - 0.2) < 1e-4
    assert reloaded.params.flag == 0
    assert reloaded.params_for(ph2).flag == 0


def test_library_discovers_folders_even_before_opening_any_photo(tmp_path):
    """Reported UX bug: Biblioteka must immediately show recent & browsable directories when app.series is None."""
    root = tmp_path / "Zdjecia"
    s1 = root / "Sesja_A"; s1.mkdir(parents=True)
    s2 = root / "Sesja_B"; s2.mkdir(parents=True)
    _make_img(s1 / "a1.jpg")
    _make_img(s1 / "a2.jpg")
    _make_img(s2 / "b1.jpg")

    # Even with series=None, resolving browse root from last_folder/recent_folders discovers s1 & s2 immediately!
    browse_dir = LIB.LibraryView.resolve_browse_dir(
        series_folder=None,
        browse_override=None,
        last_folder=str(s1),
        recent_folders=[str(s2)],
    )
    assert browse_dir == s1.resolve()

    folders = Series.discover_workspace_folders(browse_dir, "Retusz")
    found = {fp.resolve(): cnt for fp, cnt in folders}
    assert s1.resolve() in found and found[s1.resolve()] == 2
    assert s2.resolve() in found and found[s2.resolve()] == 1

    # Also test quick recent-folder counter helper
    recent_entries = LIB.LibraryView.list_recent_folders([str(s1), str(s2), str(tmp_path / "nie_istnieje")], "Retusz")
    assert len(recent_entries) == 2
    assert recent_entries[0] == (s1.resolve(), 2)
    assert recent_entries[1] == (s2.resolve(), 1)


def test_fullscreen_redesign_api_accordion_badge_and_version_093():
    # Window / fullscreen / UI redesign APIs exist on RetuszApp and LibraryView
    for m in ("apply_window_mode", "toggle_fullscreen", "_section_active_count", "_refresh_section_headers"):
        assert hasattr(APP.RetuszApp, m), f"Missing {m} on RetuszApp"
    for m in ("update_thumb", "browse_parent", "browse_to", "resolve_browse_dir", "list_recent_folders"):
        assert hasattr(LIB.LibraryView, m), f"Missing {m} on LibraryView"
    assert hasattr(DLG.SettingsDialog, "_general")

    # Section active adjustment count helper reports exact count of non-default sliders
    p0 = Params()
    assert APP.RetuszApp._section_active_count("Podstawowe", p0) == 0
    p1 = Params(exposure=0.45, contrast=0.25, hsl_sat=[0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.2])
    assert APP.RetuszApp._section_active_count("Podstawowe", p1) == 2
    assert APP.RetuszApp._section_active_count("Kolor HSL", p1) == 2

    # Clean version parity 0.9.3 across Python & Rust workspace
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    cargo = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    ver = tuple(int(x) for x in retusz.__version__.split(".")[:3])
    assert ver >= (0, 9, 3)
    assert pyproj["project"]["version"] == retusz.__version__
    assert cargo["workspace"]["package"]["version"] == retusz.__version__
