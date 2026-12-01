"""App settings (%LOCALAPPDATA%\\Retusz\\settings.json). Author: Jack4B."""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict, fields, field
from pathlib import Path
from .paths import data_dir
from .export import ExportOptions
from . import rawio

DEVICES = {
    "auto": "Automatycznie (OpenCL GPU + DirectML)",
    "ocl": "Karta graficzna OpenCL (Intel / AMD / NVIDIA) + CPU",
    "gpu": "Karta graficzna DirectML + OpenCL",
    "cpu": "Tylko procesor (CPU)",
}

DEFAULT_VIEWS = {
    "auto": "Automatycznie (Z wzorcem gdy aktywny)",
    "Wynik": "Pojedynczy (Wynik)",
    "Przed | Po": "Podwójny (Przed | Po)",
    "Z wzorcem": "Potrójny (Z wzorcem)",
    "Podział": "Podział (kurtyna Przed/Po)",
}

RAW_PROFILES = {
    "camera": "Profil aparatu (ISP + odzysk świateł)",
    "studio": "Studyjny portretowy (Filmic DRT)",
    "linear": "Neutralny liniowy (pod ColorChecker)",
}

WINDOW_MODES = {
    "maximized": "Zmaksymalizowane (cały ekran z paskiem zadań)",
    "fullscreen": "Pełny ekran bez ramek (F11)",
    "windowed": "Okno standardowe (1440×900)",
}

_MAX_RECENT_FOLDERS = 12


@dataclass
class Settings:
    jpg_quality: int = 95            # kept for older settings files; export.quality is used
    output_subfolder: str = "Retusz"
    preview_side: int = 1600
    method: str = "ai"
    show_mask: bool = False
    asked_download: bool = False
    last_folder: str = ""
    recent_folders: list[str] = field(default_factory=list)
    device: str = "auto"
    default_view: str = "auto"
    raw_profile: str = "camera"
    window_mode: str = "maximized"
    open_panels: list[str] = field(default_factory=lambda: ["Podstawowe", "Portret 3D"])
    export: dict = field(default_factory=dict)

    def add_recent_folder(self, folder: str | Path) -> None:
        """Record `folder` at the top of `recent_folders` (deduplicated, capped) and update `last_folder`."""
        try:
            p = Path(folder).resolve()
        except OSError:
            return
        if not p.is_dir():
            return
        sp = str(p)
        self.last_folder = sp
        cleaned = [sp]
        for item in self.recent_folders or []:
            try:
                rp = str(Path(item).resolve())
            except OSError:
                continue
            if rp not in cleaned:
                cleaned.append(rp)
            if len(cleaned) >= _MAX_RECENT_FOLDERS:
                break
        self.recent_folders = cleaned

    @classmethod
    def load(cls):
        try:
            d = json.loads((data_dir() / "settings.json").read_text(encoding="utf-8"))
            names = {f.name for f in fields(cls)}
            s = cls(**{k: v for k, v in d.items() if k in names})
        except (OSError, ValueError, TypeError):
            s = cls()
        s.jpg_quality = max(60, min(100, int(s.jpg_quality)))
        if s.device not in DEVICES:
            s.device = "auto"
        if s.default_view not in DEFAULT_VIEWS:
            s.default_view = "auto"
        if s.raw_profile not in RAW_PROFILES:
            s.raw_profile = "camera"
        if s.window_mode not in WINDOW_MODES:
            s.window_mode = "maximized"
        if not isinstance(s.recent_folders, list):
            s.recent_folders = []
        s.recent_folders = [str(x) for x in s.recent_folders if isinstance(x, str) and x.strip()][:_MAX_RECENT_FOLDERS]
        if s.last_folder and s.last_folder not in s.recent_folders:
            try:
                if Path(s.last_folder).is_dir():
                    s.recent_folders.insert(0, str(Path(s.last_folder).resolve()))
                    s.recent_folders = s.recent_folders[:_MAX_RECENT_FOLDERS]
            except OSError:
                pass
        if not isinstance(s.open_panels, list) or not s.open_panels:
            s.open_panels = ["Podstawowe", "Portret 3D"]
        if not isinstance(s.export, dict) or not s.export:
            s.export = {"quality": s.jpg_quality}
        s.export = ExportOptions.from_dict(s.export).to_dict()
        rawio.set_profile(s.raw_profile)
        return s

    def export_options(self) -> ExportOptions:
        return ExportOptions.from_dict(self.export)

    def save(self):
        rawio.set_profile(self.raw_profile)
        (data_dir() / "settings.json").write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")
