"""Moduł Biblioteka (G) w układzie studyjnym (v0.9.3):
- Lewy panel: Ostatnie foldery, Przeglądarka katalogów roboczych (zawsze widoczna od startu — również przed
  otwarciem pierwszego zdjęcia — z przyciskiem ↑ Wyżej i skrótami Obrazy/Pulpit/Dom) oraz Kolekcje Smart z licznikami.
- Środkowa siatka kart (Contact Sheet, 3 lub 4 kolumny): natychmiastowe ładowanie miniatur na żywo (update_thumb),
  plakietka RAW, dwuklik otwierający w Edycji (D), 1-klikowe przypisanie wzorca („♦ Wzorzec…”) oraz stan powitalny.
- Prawy dok: Inspektor Wzorców i Serii z Pulą Wzorców i auto-parowaniem OKLab.

Author: Jack4B.
"""
from __future__ import annotations
from pathlib import Path
from tkinter import filedialog
import customtkinter as ctk
from . import theme as T
from .. import imageio, rawio
from ..sidecar import Series


_SMART_COLLECTIONS = (
    "Wszystkie",
    "Flaga ⚑",
    "Wybrane ★",
    "Własny wzorzec ♦",
    "Edytowane ●",
    "Odrzucone ✕",
)


class LibraryView(ctk.CTkFrame):
    @staticmethod
    def _default_user_pictures_dir() -> Path:
        home = Path.home()
        for name in ("Pictures", "Obrazy", "Desktop", "Pulpit"):
            cand = home / name
            if cand.is_dir():
                return cand.resolve()
        return home.resolve()

    @classmethod
    def resolve_browse_dir(
        cls,
        series_folder: Path | None,
        browse_override: Path | None,
        last_folder: str | None,
        recent_folders: list[str] | None,
    ) -> Path:
        """Resolve which directory the Library folder browser should display — works even when no photo is open yet."""
        for cand in (browse_override, series_folder):
            if cand is not None:
                try:
                    p = Path(cand).resolve()
                    if p.is_dir():
                        return p
                except OSError:
                    pass
        if last_folder:
            try:
                p = Path(last_folder).resolve()
                if p.is_dir():
                    return p
            except OSError:
                pass
        for item in recent_folders or []:
            try:
                p = Path(item).resolve()
                if p.is_dir():
                    return p
            except OSError:
                pass
        return cls._default_user_pictures_dir()

    @staticmethod
    def list_recent_folders(recent_folders: list[str] | None, output_subfolder: str = "Retusz") -> list[tuple[Path, int]]:
        """Return existing recent folders with their photo counts (excluding the export subfolder)."""
        out: list[tuple[Path, int]] = []
        seen: set[Path] = set()
        out_name = (output_subfolder or "retusz").lower()
        for item in recent_folders or []:
            try:
                p = Path(item).resolve()
            except OSError:
                continue
            if p in seen or not p.is_dir() or p.name.lower() == out_name:
                continue
            seen.add(p)
            try:
                cnt = len([img for img in imageio.list_images(p) if img.parent.resolve() == p])
            except Exception:
                cnt = 0
            out.append((p, cnt))
        return out

    def __init__(self, master, app):
        super().__init__(master, fg_color=T.BG)
        self.app = app
        self.filter_mode = "Wszystkie"
        self.search_query = ""
        self.grid_cols = 3
        self.browse_dir: Path | None = None
        self.selected: set[int] = set()
        self.card_widgets: list[ctk.CTkFrame] = []
        self.thumb_buttons: dict[Path, ctk.CTkButton] = {}
        self.folder_widgets: list[ctk.CTkBaseClass] = []
        self.recent_widgets: list[ctk.CTkBaseClass] = []
        self.collection_btns: dict[str, ctk.CTkButton] = {}

        # Single, clean Library filter & action toolbar (top module switch & Export live in the persistent app top bar)
        bar = ctk.CTkFrame(self, fg_color=T.PANEL, corner_radius=8, height=40)
        bar.pack(fill="x", padx=12, pady=(4, 6))
        bar.pack_propagate(False)

        self.filter_seg = T.segmented(bar, list(_SMART_COLLECTIONS), command=self._on_filter)
        self.filter_seg.configure(height=27, font=T.font(11))
        self.filter_seg.set("Wszystkie")
        self.filter_seg.pack(side="left", padx=(6, 8), pady=6)

        self.search_entry = ctk.CTkEntry(
            bar, width=156, height=27, fg_color=T.CARD, border_color=T.BORDER,
            text_color=T.TEXT, placeholder_text="Szukaj pliku…", font=T.font(11)
        )
        self.search_entry.pack(side="left", padx=(0, 8), pady=6)
        self.search_entry.bind("<KeyRelease>", self._on_search)

        self.cols_seg = T.segmented(bar, ["3 kol.", "4 kol."], command=self._on_cols)
        self.cols_seg.configure(height=27, font=T.font(10))
        self.cols_seg.set("3 kol.")
        self.cols_seg.pack(side="right", padx=(6, 6), pady=6)

        b_clr = T.button(bar, "Odznacz", self.clear_selection, width=68)
        b_clr.configure(height=27, font=T.font(11)); b_clr.pack(side="right", padx=(0, 2), pady=6)
        b_sel = T.button(bar, "Zaznacz", self.select_visible, width=72)
        b_sel.configure(height=27, font=T.font(11)); b_sel.pack(side="right", padx=(0, 3), pady=6)
        b_add = T.button(bar, "+ Dodaj zdjęcia…", self.app.add_photos, width=124)
        b_add.configure(height=27, font=T.font(11)); b_add.pack(side="right", padx=(0, 4), pady=6)

        # Body: 3-pane studio Library layout:
        # Left = Recent + Folder Browser + Smart Collections | Center = Contact-Sheet Grid | Right = Reference & Batch Inspector
        body = ctk.CTkFrame(self, fg_color=T.BG)
        body.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        # ---- Left Pane: Folders & Smart Collections ----
        left = ctk.CTkFrame(body, fg_color=T.CARD, width=256, corner_radius=10, border_width=1, border_color=T.BORDER)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        # Quick actions: Open folder / Pick files
        f_top = ctk.CTkFrame(left, fg_color=T.CARD)
        f_top.pack(fill="x", padx=10, pady=(10, 4))
        b_of = T.button(f_top, "Otwórz folder…", self.app.open_folder, accent=True, width=116)
        b_of.configure(height=27, font=T.font(11, "bold")); b_of.pack(side="left", fill="x", expand=True, padx=(0, 4))
        b_os = T.button(f_top, "Pliki…", self.app.open_photo, width=82)
        b_os.configure(height=27, font=T.font(11)); b_os.pack(side="right")

        # Recent folders (persisted across sessions, always visible on launch!)
        T.label(left, "Ostatnie katalogi", 11, T.MUTED, weight="bold").pack(anchor="w", padx=12, pady=(4, 2))
        self.recent_scroll = ctk.CTkScrollableFrame(left, fg_color=T.PANEL, corner_radius=8, height=84)
        self.recent_scroll.pack(fill="x", padx=10, pady=(0, 6))

        # Directory browser with Up button & system shortcuts
        nav_hdr = ctk.CTkFrame(left, fg_color=T.CARD)
        nav_hdr.pack(fill="x", padx=10, pady=(2, 2))
        T.label(nav_hdr, "Przeglądarka folderów", 11, T.MUTED, weight="bold").pack(side="left", padx=(2, 0))
        b_up = T.button(nav_hdr, "↑ Wyżej", self.browse_parent, width=62)
        b_up.configure(height=21, font=T.font(10), corner_radius=5); b_up.pack(side="right")

        self.cur_dir_lbl = T.label(left, "", 10, T.ACCENT, anchor="w")
        self.cur_dir_lbl.pack(fill="x", padx=12, pady=(0, 2))

        quick_row = ctk.CTkFrame(left, fg_color=T.CARD)
        quick_row.pack(fill="x", padx=10, pady=(0, 4))
        for q_lbl, q_names in (("Obrazy", ("Pictures", "Obrazy")), ("Pulpit", ("Desktop", "Pulpit")), ("Dom", ())):
            def _go(names=q_names):
                home = Path.home()
                target = next((home / n for n in names if (home / n).is_dir()), home)
                self.browse_to(target)
            qb = T.button(quick_row, q_lbl, _go, width=72)
            qb.configure(height=21, font=T.font(10), corner_radius=5)
            qb.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.folder_scroll = ctk.CTkScrollableFrame(left, fg_color=T.PANEL, corner_radius=8)
        self.folder_scroll.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # Smart collections with live counts (compact 2-column 3x2 grid — all 6 always visible)
        T.label(left, "Kolekcje Smart", 11, T.MUTED, weight="bold").pack(anchor="w", padx=12, pady=(0, 3))
        col_box = ctk.CTkFrame(left, fg_color=T.CARD)
        col_box.pack(fill="x", padx=10, pady=(0, 10))
        col_box.grid_columnconfigure(0, weight=1, uniform="scol")
        col_box.grid_columnconfigure(1, weight=1, uniform="scol")
        for idx_c, col_name in enumerate(_SMART_COLLECTIONS):
            cb = ctk.CTkButton(
                col_box, text=col_name, anchor="w", width=110, height=24, corner_radius=6,
                fg_color=T.BTN, hover_color=T.BTN_HOVER, text_color=T.TEXT,
                border_width=1, border_color=T.BORDER, font=T.font(10),
                command=lambda c=col_name: self._set_collection(c)
            )
            cb.grid(row=idx_c // 2, column=idx_c % 2, padx=2, pady=2, sticky="ew")
            self.collection_btns[col_name] = cb

        # ---- Center Pane: Scrollable Contact-Sheet Grid (3 or 4 columns) ----
        self.grid_scroll = ctk.CTkScrollableFrame(body, fg_color=T.PANEL, corner_radius=10)
        self.grid_scroll.pack(side="left", fill="both", expand=True, padx=(0, 10))
        self._configure_grid_cols()

        # ---- Right Pane: Reference Pool & Per-Photo Pairing Inspector ----
        side = ctk.CTkFrame(body, fg_color=T.CARD, width=296, corner_radius=10, border_width=1, border_color=T.BORDER)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)

        T.label(side, "Inspektor Wzorców i Serii", 14, weight="bold").pack(anchor="w", padx=14, pady=(12, 2))
        self.sel_lbl = T.label(side, "Zaznaczone zdjęcia: 0", 11, T.MUTED)
        self.sel_lbl.pack(anchor="w", padx=14, pady=(0, 8))

        T.label(side, "Wzorzec dla zaznaczonych:", 12, weight="bold", anchor="w").pack(anchor="w", padx=14, pady=(2, 3))
        T.button(side, "♦ Przypisz własny wzorzec…", self.assign_ref_file, accent=True, width=266).pack(padx=14, pady=2)
        T.button(side, "Przypisz tablicę ColorChecker 24…", self.assign_cc_file, width=266).pack(padx=14, pady=2)
        T.button(side, "Używaj domyślnego wzorca serii", self.assign_series_ref, width=266).pack(padx=14, pady=2)
        T.button(side, "Brak wzorca (samodzielny edytor)", self.assign_no_ref, width=266).pack(padx=14, pady=(2, 8))

        T.label(side, "Pula Wzorców Serii (AI):", 12, weight="bold", anchor="w").pack(anchor="w", padx=14, pady=(4, 2))
        self.pool_lbl = T.label(side, "Wzorce w puli: 0", 11, T.MUTED, anchor="w")
        self.pool_lbl.pack(anchor="w", padx=14, pady=(0, 3))
        T.button(side, "+ Dodaj wzorce do puli (wiele)…", self.add_references_to_pool, width=266).pack(padx=14, pady=2)
        T.button(side, "★ Auto-dopasuj wzorce z puli (AI)", self.auto_match_pool_references, width=266).pack(padx=14, pady=(2, 6))

        self.pool_menu = ctk.CTkOptionMenu(
            side, values=["(Wybierz wzorzec z puli)"],
            command=self.assign_pool_reference_by_name, width=266, height=26,
            fg_color=T.BTN, button_color=T.BTN, button_hover_color=T.BTN_HOVER, text_color=T.TEXT,
            font=T.font(11), dropdown_font=T.font(11)
        )
        self.pool_menu.pack(padx=14, pady=(0, 10))

        T.label(side, "Ocena zaznaczonych (★):", 12, anchor="w").pack(anchor="w", padx=14, pady=(2, 3))
        r_row = ctk.CTkFrame(side, fg_color=T.CARD)
        r_row.pack(fill="x", padx=14, pady=(0, 8))
        for stars in range(6):
            txt = "0" if stars == 0 else f"{stars}★"
            b = T.button(r_row, txt, lambda s=stars: self.set_rating_selected(s), width=40)
            b.configure(height=24, font=T.font(11))
            b.pack(side="left", padx=(0, 3))

        T.label(side, "Zastosuj preset do zaznaczonych:", 12, anchor="w").pack(anchor="w", padx=14, pady=(2, 3))
        self.preset_menu = ctk.CTkOptionMenu(
            side, values=[p.name for p in self.app.presets],
            command=self.apply_preset_selected, width=266, height=26,
            fg_color=T.BTN, button_color=T.BTN, button_hover_color=T.BTN_HOVER, text_color=T.TEXT,
            font=T.font(11), dropdown_font=T.font(11)
        )
        self.preset_menu.pack(padx=14, pady=(0, 8))

        self.info_lbl = T.label(
            side,
            "▸ Dwuklik na miniaturze otwiera zdjęcie od razu w Edycji (D).\n"
            "▸ Kliknięcie katalogu po lewej wczytuje całą sesję i podfoldery.",
            10, T.MUTED, justify="left", wraplength=266
        )
        self.info_lbl.pack(anchor="w", padx=14, pady=(4, 8))

    def _configure_grid_cols(self):
        for c in range(4):
            self.grid_scroll.grid_columnconfigure(c, weight=1 if c < self.grid_cols else 0, uniform="lib_col" if c < self.grid_cols else "")

    def _on_cols(self, val: str):
        self.grid_cols = 4 if val.startswith("4") else 3
        self._configure_grid_cols()
        self.refresh()

    def _on_search(self, _e=None):
        q = self.search_entry.get().strip().lower()
        if q != self.search_query:
            self.search_query = q
            self.refresh()

    def browse_to(self, path: Path):
        try:
            p = Path(path).resolve()
        except OSError:
            return
        if not p.is_dir():
            return
        self.browse_dir = p
        self._refresh_folder_tree()

    def browse_parent(self):
        cur = self.resolve_browse_dir(
            self.app.series.folder if self.app.series else None,
            self.browse_dir,
            self.app.settings.last_folder,
            self.app.settings.recent_folders,
        )
        if cur.parent and cur.parent != cur:
            self.browse_to(cur.parent)

    def _open_folder_from_tree(self, path: Path):
        self.browse_dir = path.resolve()
        self.selected.clear()
        self.app.open_path(path)
        self.refresh()

    def _set_collection(self, col_name: str):
        self.filter_mode = col_name
        if col_name in _SMART_COLLECTIONS:
            self.filter_seg.set(col_name)
        self.refresh()

    def _on_filter(self, val: str):
        self.filter_mode = val
        self.refresh()

    def _target_indices(self) -> list[int]:
        if self.selected:
            return sorted(i for i in self.selected if 0 <= i < len(self.app.photos))
        if 0 <= self.app.idx < len(self.app.photos):
            return [self.app.idx]
        return []

    def select_visible(self):
        for i in self._visible_indices():
            self.selected.add(i)
        self.refresh()

    def clear_selection(self):
        self.selected.clear()
        self.refresh()

    def _matches_collection(self, p: Path, pr, mode: str) -> bool:
        ser = self.app.series
        if mode.startswith("Flaga"):
            return bool(pr and getattr(pr, "flag", 0) >= 1)
        if mode.startswith("Odrzucone"):
            return bool(pr and getattr(pr, "flag", 0) < 0)
        if mode.startswith("Wybrane"):
            return bool(pr and pr.rating >= 1)
        if mode.startswith("Własny wzorzec"):
            return bool(pr and pr.reference_path and pr.reference_path != "__none__")
        if mode.startswith("Edytowane"):
            return bool(ser and ser.has_override(p))
        return True

    def _visible_indices(self) -> list[int]:
        out = []
        ser = self.app.series
        q = self.search_query
        for i, p in enumerate(self.app.photos):
            if q and q not in p.name.lower():
                continue
            pr = ser.params_for(p) if ser else None
            if not self._matches_collection(p, pr, self.filter_mode):
                continue
            out.append(i)
        return out

    def toggle_photo_flag(self, idx: int):
        if not self.app.series or not (0 <= idx < len(self.app.photos)):
            return
        ph = self.app.photos[idx]
        p = self.app.series.params_for(ph)
        cur = getattr(p, "flag", 0)
        nxt = 1 if cur == 0 else (-1 if cur == 1 else 0)
        p.flag = nxt
        self.app.series.set_override(ph, p)
        if idx == self.app.idx:
            self.app.params.flag = nxt
            self.app._update_flag_btns(nxt)
        self.refresh()

    def toggle_select(self, idx: int):
        if idx in self.selected:
            self.selected.discard(idx)
        else:
            self.selected.add(idx)
        self.refresh()

    def open_in_develop(self, idx: int):
        self.app.hide_library()
        if idx != self.app.idx:
            self.app.select(idx)

    def set_photo_rating(self, idx: int, stars: int):
        if not self.app.series or not (0 <= idx < len(self.app.photos)):
            return
        ph = self.app.photos[idx]
        p = self.app.series.params_for(ph)
        p.rating = stars
        self.app.series.set_override(ph, p)
        if idx == self.app.idx:
            self.app.params.rating = stars
            self.app._update_star_btns(stars)
        self.refresh()

    def set_rating_selected(self, stars: int):
        if not self.app.series:
            return
        for idx in self._target_indices():
            ph = self.app.photos[idx]
            p = self.app.series.params_for(ph)
            p.rating = stars
            self.app.series.set_override(ph, p)
            if idx == self.app.idx:
                self.app.params.rating = stars
                self.app._update_star_btns(stars)
        self.refresh()

    def _assign_ref_to_indices(self, indices: list[int], ref_path: str | None, cc: bool = False):
        if not self.app.series:
            return
        for idx in indices:
            if not (0 <= idx < len(self.app.photos)):
                continue
            ph = self.app.photos[idx]
            p = self.app.series.params_for(ph)
            p.reference_path = ref_path
            p.ref_colorchecker = cc
            self.app.series.set_override(ph, p)
            if idx == self.app.idx:
                self.app.params.reference_path = ref_path
                self.app.params.ref_colorchecker = cc
        self.app.series.save()
        self.app._refresh_strip_marks()
        if 0 <= self.app.idx < len(self.app.photos):
            self.app._sync_photo_reference()
        self.refresh()

    def _assign_ref_to_targets(self, ref_path: str | None, cc: bool = False):
        self._assign_ref_to_indices(self._target_indices(), ref_path, cc=cc)

    def assign_ref_for_single_photo(self, idx: int):
        from .app import PHOTO_TYPES
        if not (0 <= idx < len(self.app.photos)):
            return
        ph = self.app.photos[idx]
        p = filedialog.askopenfilename(
            title=f"Wybierz własny wzorzec kolorystyczny dla zdjęcia {ph.name}",
            initialdir=self.app.settings.last_folder or None,
            filetypes=PHOTO_TYPES,
        )
        if p:
            self._assign_ref_to_indices([idx], str(Path(p)), cc=False)

    def assign_ref_file(self):
        from .app import PHOTO_TYPES
        p = filedialog.askopenfilename(title="Wybierz wzorzec dla zaznaczonych zdjęć",
                                       initialdir=self.app.settings.last_folder or None, filetypes=PHOTO_TYPES)
        if p:
            self._assign_ref_to_targets(str(Path(p)), cc=False)

    def assign_cc_file(self):
        from .app import PHOTO_TYPES
        p = filedialog.askopenfilename(title="Wybierz tablicę ColorChecker 24 dla zaznaczonych zdjęć",
                                       initialdir=self.app.settings.last_folder or None, filetypes=PHOTO_TYPES)
        if p:
            self._assign_ref_to_targets(str(Path(p)), cc=True)

    def assign_series_ref(self):
        self._assign_ref_to_targets(None, cc=False)

    def assign_no_ref(self):
        self._assign_ref_to_targets("__none__", cc=False)

    def add_references_to_pool(self):
        from .app import PHOTO_TYPES
        paths = filedialog.askopenfilenames(
            title="Dodaj jeden lub więcej wzorców do Puli Wzorców Serii",
            initialdir=self.app.settings.last_folder or None,
            filetypes=PHOTO_TYPES,
        )
        if not paths:
            return
        if self.app.series is None:
            self.app.series = Series(Path(paths[0]).parent)
        for p in paths:
            self.app.series.add_to_reference_bank(Path(p))
        self.app.series.save()
        self.app._refresh_photo_ref_menu()
        self.refresh()

    def auto_match_pool_references(self):
        if not self.app.series or not self.app.photos:
            return
        if not self.app.series.reference_bank and not self.app.series.reference:
            self.add_references_to_pool()
            if not self.app.series or not self.app.series.reference_bank:
                return
        mapping = self.app.series.auto_match_references(self.app.photos)
        if 0 <= self.app.idx < len(self.app.photos):
            cur_ph = self.app.photos[self.app.idx]
            self.app.params = self.app.series.params_for(cur_ph)
            self.app._refresh_photo_ref_menu()
            self.app._sync_photo_reference()
        self.app._refresh_strip_marks()
        self.app._set_status(f"Auto-dopasowano wzorce z puli ({len(self.app.series.reference_bank)}) do {len(mapping)} zdjęć w serii.")
        self.refresh()

    def assign_pool_reference_by_name(self, name: str):
        if not self.app.series or name.startswith("("):
            return
        match = next((b for b in self.app.series.reference_bank if b.name == name), None)
        if match is not None:
            self._assign_ref_to_targets(str(match), cc=False)

    def apply_preset_selected(self, name: str):
        if not self.app.series:
            return
        pr = next((x for x in self.app.presets if x.name == name), None)
        if pr is None:
            return
        for idx in self._target_indices():
            ph = self.app.photos[idx]
            cur = self.app.series.params_for(ph)
            upd = pr.apply_to(cur)
            upd.rating = cur.rating
            upd.flag = getattr(cur, "flag", 0)
            upd.reference_path = cur.reference_path
            upd.ref_colorchecker = cur.ref_colorchecker
            self.app.series.set_override(ph, upd)
            if idx == self.app.idx:
                self.app.params = upd
                self.app._load_params_into_ui(upd)
                self.app.request_render()
        self.refresh()

    def update_thumb(self, photo_path: Path, ctk_img) -> None:
        """Update a single thumbnail card in-place as background loading finishes (no grid flicker!)."""
        btn = self.thumb_buttons.get(photo_path)
        if btn is not None:
            try:
                if btn.winfo_exists():
                    btn.configure(image=ctk_img, text="")
            except Exception:
                pass

    def _refresh_recent_folders(self):
        for w in self.recent_widgets:
            w.destroy()
        self.recent_widgets.clear()
        ser_dir = self.app.series.folder.resolve() if self.app.series else None
        entries = self.list_recent_folders(self.app.settings.recent_folders, self.app.settings.output_subfolder)
        if not entries:
            lbl = T.label(self.recent_scroll, "Brak ostatnich katalogów.\nKliknij „Otwórz folder…”.", 10, T.MUTED, justify="left")
            lbl.pack(anchor="w", padx=6, pady=6)
            self.recent_widgets.append(lbl)
            return
        name_counts: dict[str, int] = {}
        for fpath, _ in entries:
            name_counts[fpath.name] = name_counts.get(fpath.name, 0) + 1
        for fpath, count in entries:
            is_cur = (ser_dir is not None and fpath == ser_dir)
            raw_nm = f"{fpath.parent.name}/{fpath.name}" if name_counts.get(fpath.name, 0) > 1 and fpath.parent.name else fpath.name
            nm = raw_nm if len(raw_nm) <= 20 else "…" + raw_nm[-19:]
            fb = ctk.CTkButton(
                self.recent_scroll, text=f"● {nm} ({count})" if is_cur else f"▸ {nm} ({count})",
                anchor="w", width=212, height=24, corner_radius=6,
                fg_color="#4A361C" if is_cur else T.CARD,
                hover_color=T.BTN_HOVER,
                text_color=T.ACCENT if is_cur else T.TEXT,
                font=T.font(11, "bold" if is_cur else "normal"),
                command=lambda p=fpath: self._open_folder_from_tree(p)
            )
            fb.pack(fill="x", padx=3, pady=1)
            self.recent_widgets.append(fb)

    def _refresh_folder_tree(self):
        self._refresh_recent_folders()
        for w in self.folder_widgets:
            w.destroy()
        self.folder_widgets.clear()

        ser_dir = self.app.series.folder.resolve() if self.app.series else None
        cur_dir = self.resolve_browse_dir(
            ser_dir,
            self.browse_dir,
            self.app.settings.last_folder,
            self.app.settings.recent_folders,
        )
        disp_dir = str(cur_dir)
        if len(disp_dir) > 32:
            disp_dir = "…" + disp_dir[-31:]
        self.cur_dir_lbl.configure(text=disp_dir)

        folders = Series.discover_workspace_folders(cur_dir, self.app.settings.output_subfolder)
        # Also include direct subdirectories (even without immediate photos) so user can drill into nested sessions!
        known = {fp.resolve() for fp, _ in folders}
        out_name = (self.app.settings.output_subfolder or "retusz").lower()
        sub_dirs: list[Path] = []
        try:
            for d in sorted(cur_dir.iterdir()):
                if d.is_dir() and not d.name.startswith(".") and d.name.lower() != out_name:
                    dr = d.resolve()
                    if dr not in known:
                        sub_dirs.append(dr)
                        if len(sub_dirs) >= 24:
                            break
        except OSError:
            pass

        for fpath, count in folders:
            is_cur = (ser_dir is not None and fpath.resolve() == ser_dir)
            nm = fpath.name if len(fpath.name) <= 19 else fpath.name[:16] + "…"
            label = f"▸ {nm} ({count})"
            fb = ctk.CTkButton(
                self.folder_scroll, text=label, anchor="w", width=212, height=24, corner_radius=6,
                fg_color="#5A4120" if is_cur else T.CARD,
                hover_color=T.BTN_HOVER,
                text_color=T.ACCENT if is_cur else T.TEXT,
                font=T.font(11, "bold" if is_cur else "normal"),
                command=lambda p=fpath: self._open_folder_from_tree(p)
            )
            fb.pack(fill="x", padx=3, pady=1)
            self.folder_widgets.append(fb)

        for d in sub_dirs:
            nm = d.name if len(d.name) <= 20 else d.name[:17] + "…"
            fb = ctk.CTkButton(
                self.folder_scroll, text=f"↳ {nm}/", anchor="w", width=212, height=23, corner_radius=6,
                fg_color="transparent", hover_color=T.BTN_HOVER, text_color=T.MUTED,
                font=T.font(10), command=lambda p=d: self.browse_to(p)
            )
            fb.pack(fill="x", padx=3, pady=1)
            self.folder_widgets.append(fb)

    def _refresh_collection_counts(self):
        ser = self.app.series
        photos = self.app.photos
        params_cache = [ser.params_for(ph) if ser else None for ph in photos]
        short_lbl = {
            "Wszystkie": "Wszystkie",
            "Flaga ⚑": "Flaga ⚑",
            "Wybrane ★": "Wybrane ★",
            "Własny wzorzec ♦": "Wzorzec ♦",
            "Edytowane ●": "Edytowane ●",
            "Odrzucone ✕": "Odrzucone ✕",
        }
        for cname, btn in self.collection_btns.items():
            cnt = sum(1 for ph, pr in zip(photos, params_cache) if self._matches_collection(ph, pr, cname))
            active = (self.filter_mode == cname)
            btn.configure(
                text=f"{short_lbl.get(cname, cname)} ({cnt})",
                fg_color="#3E3222" if active else T.BTN,
                border_color=T.ACCENT if active else T.BORDER,
                text_color=T.ACCENT if active else T.TEXT,
                font=T.font(10, "bold" if active else "normal"),
            )

    def _render_empty_state(self):
        box = ctk.CTkFrame(self.grid_scroll, fg_color=T.CARD, corner_radius=12, border_width=1, border_color=T.BORDER)
        box.grid(row=0, column=0, columnspan=self.grid_cols, padx=32, pady=48, sticky="ew")
        self.card_widgets.append(box)
        if not self.app.photos:
            T.label(box, "Biblioteka sesji — gotowa do pracy", 17, T.TEXT, weight="bold").pack(pady=(26, 6))
            T.label(
                box,
                "Wybierz katalog po lewej stronie (Ostatnie katalogi lub Przeglądarka folderów)\n"
                "albo otwórz nowy folder ze zdjęciami JPG / PNG / TIFF / RAW (NEF, CR2, CR3, ARW, DNG).",
                12, T.MUTED, justify="center"
            ).pack(padx=24, pady=(0, 18))
            row = ctk.CTkFrame(box, fg_color=T.CARD)
            row.pack(pady=(0, 26))
            T.button(row, "Otwórz folder ze zdjęciami…", self.app.open_folder, accent=True, width=210).pack(side="left", padx=6)
            T.button(row, "Wybierz konkretne pliki…", self.app.open_photo, width=180).pack(side="left", padx=6)
        else:
            T.label(box, "Brak zdjęć pasujących do aktywnego filtra", 15, T.TEXT, weight="bold").pack(pady=(24, 6))
            T.label(box, f"Filtr: „{self.filter_mode}”" + (f" · szukane: „{self.search_query}”" if self.search_query else ""),
                    12, T.MUTED).pack(pady=(0, 14))
            T.button(box, "Pokaż wszystkie zdjęcia", lambda: self._clear_filters(), width=180).pack(pady=(0, 24))

    def _clear_filters(self):
        self.search_query = ""
        self.search_entry.delete(0, "end")
        self._set_collection("Wszystkie")

    def refresh(self):
        for w in self.card_widgets:
            w.destroy()
        self.card_widgets.clear()
        self.thumb_buttons.clear()
        self._refresh_folder_tree()
        self._refresh_collection_counts()

        ser = self.app.series
        bank = ser.reference_bank if ser else []
        self.pool_lbl.configure(text=f"Wzorce w puli: {len(bank)}")
        pool_vals = [b.name for b in bank] if bank else ["(Wybierz wzorzec z puli)"]
        self.pool_menu.configure(values=pool_vals)
        self.pool_menu.set(pool_vals[0])

        vis = self._visible_indices()
        targets = self._target_indices()
        self.sel_lbl.configure(text=f"Zaznaczone zdjęcia: {len(targets)}  (widoczne: {len(vis)}/{len(self.app.photos)})")

        if not vis:
            self._render_empty_state()
            return

        cols = self.grid_cols
        for pos, i in enumerate(vis):
            ph = self.app.photos[i]
            p = ser.params_for(ph) if ser else self.app.params
            is_sel = (i in self.selected) or (not self.selected and i == self.app.idx)
            border_c = T.ACCENT if is_sel else T.BORDER

            card = ctk.CTkFrame(self.grid_scroll, fg_color=T.CARD, corner_radius=9, border_width=2, border_color=border_c)
            card.grid(row=pos // cols, column=pos % cols, padx=6, pady=6, sticky="nsew")
            self.card_widgets.append(card)

            # Thumbnail button (live-updated via update_thumb; double-click jumps straight to Edycja)
            im = self.app.thumbs.get(ph)
            tbtn = ctk.CTkButton(
                card, text="" if im is not None else "Wczytuję…", image=im, width=156, height=108,
                fg_color=T.PANEL, hover_color=T.BTN_HOVER, text_color=T.MUTED, corner_radius=6,
                command=lambda idx=i: self.toggle_select(idx)
            )
            tbtn.pack(padx=8, pady=(8, 4), fill="x")
            tbtn.bind("<Double-Button-1>", lambda _e, idx=i: self.open_in_develop(idx))
            self.thumb_buttons[ph] = tbtn

            # Header row: Filename + Flag + Edited dot + RAW badge
            hdr = ctk.CTkFrame(card, fg_color=T.CARD)
            hdr.pack(fill="x", padx=8)
            edited = ser.has_override(ph) if ser else False
            fl = getattr(p, "flag", 0)
            fl_prefix = "⚑ " if fl > 0 else ("✕ " if fl < 0 else "")
            max_len = 18 if cols == 4 else 22
            name_txt = fl_prefix + ("● " if edited else "") + (ph.name if len(ph.name) <= max_len else ph.name[:max_len - 3] + "…")
            name_col = "#72CF88" if fl > 0 else ("#E06868" if fl < 0 else (T.ACCENT if edited else T.TEXT))
            T.label(hdr, name_txt, 11, name_col, weight="bold").pack(side="left")
            if rawio.is_raw(ph):
                badge = ctk.CTkLabel(
                    hdr, text="RAW", fg_color="#3D3122", text_color=T.ACCENT,
                    font=T.font(9, "bold"), corner_radius=4, width=30, height=16
                )
                badge.pack(side="right")

            # Reference badge
            has_own_ref = bool(p.reference_path and p.reference_path != "__none__")
            if p.reference_path == "__none__":
                ref_txt = "Tryb: Samodzielny"
            elif has_own_ref:
                prefix = "♦ CC24: " if p.ref_colorchecker else "♦ Własny: "
                ref_txt = prefix + Path(p.reference_path).name[:18]
            elif ser and ser.reference:
                ref_txt = "Seria: " + ser.reference.name[:18]
            else:
                ref_txt = "Tryb: Samodzielny"
            T.label(card, ref_txt, 10, T.ACCENT if has_own_ref else T.MUTED).pack(anchor="w", padx=8, pady=(1, 4))

            # Bottom row: Flag + Stars + Per-photo reference + Edit button
            bot = ctk.CTkFrame(card, fg_color=T.CARD)
            bot.pack(fill="x", padx=8, pady=(0, 8))
            fl_btn = T.button(bot, "⚑" if fl >= 0 else "✕", lambda idx=i: self.toggle_photo_flag(idx), width=24)
            fl_btn.configure(height=23, font=T.font(10),
                             border_color="#72CF88" if fl > 0 else ("#E06868" if fl < 0 else T.BORDER),
                             text_color="#72CF88" if fl > 0 else ("#E06868" if fl < 0 else T.MUTED))
            fl_btn.pack(side="left", padx=(0, 2))

            stars_txt = "★" * p.rating + "☆" * (5 - p.rating)
            s_btn = T.button(bot, stars_txt, lambda idx=i, cur=p.rating: self.set_photo_rating(idx, (cur + 1) % 6), width=54)
            s_btn.configure(height=23, font=T.font(9), text_color=T.ACCENT if p.rating > 0 else T.MUTED)
            s_btn.pack(side="left")

            e_btn = T.button(bot, "Edytuj", lambda idx=i: self.open_in_develop(idx), accent=(i == self.app.idx), width=52)
            e_btn.configure(height=23, font=T.font(10, "bold" if i == self.app.idx else "normal"))
            e_btn.pack(side="right")

            r_btn = T.button(bot, "♦ Wzorzec", lambda idx=i: self.assign_ref_for_single_photo(idx), width=62)
            r_btn.configure(height=23, font=T.font(9))
            r_btn.pack(side="right", padx=2)
